"""Does a ball skill squat onto its toes when it starts from the robot's stand?

Replays the real-robot failure of 2026-11-27 in simulation. On hardware, dribble v13b
was switched on from Booster's stand (knees 0.2-0.3 rad, head level) and sank in 0.2 s
into a wide squat (knees 1.6, hip roll +-0.65, ankle pitch on its -0.75 stop, so the
feet tipped toe-down) and stayed there. Four starts, 256 robots each, command (0, 0)
or a slow dribble:

- trained start: the ball-skill default pose, ball 0.4-1 m ahead (seen);
- stand start: the recorded stand pose, ball ahead;
- trained start, ball out of view (3-4 m behind the robot);
- stand start, ball out of view.

After 3 s it reports the median knee, ankle pitch and |hip roll|, the trunk height,
the toe-down angle of the feet (hip + knee + ankle pitch, plus trunk pitch), the share
of robots squatting (knee > 1.2 rad) and falls.

Run with:
  uv run python scripts/dribbling/check_stand_squat.py <dribble.pt> [stand.npz]

``stand.npz`` holds ``q`` (22 joint angles, mjlab order) for the stand pose; without
it the stand recorded on the robot (2026-11-27 17:59) is used.
"""

import math
import sys
from dataclasses import asdict

import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp.ball_command import BallVelocityCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Dribble-Flat-Booster-K1"
N = 256
SECONDS = 3.0
# Recorded on the robot just before the switch (mjlab joint order).
REAL_STAND = {
  "AAHead_yaw": 0.02,
  "Head_pitch": 0.0,
  "ALeft_Shoulder_Pitch": -0.03,
  "Left_Shoulder_Roll": -1.38,
  "ARight_Shoulder_Pitch": -0.04,
  "Right_Shoulder_Roll": 1.42,
  "Left_Hip_Pitch": -0.18,
  "Left_Hip_Roll": 0.11,
  "Left_Knee_Pitch": 0.28,
  "Left_Ankle_Pitch": -0.14,
  "Left_Ankle_Roll": -0.03,
  "Right_Hip_Pitch": -0.14,
  "Right_Hip_Roll": 0.08,
  "Right_Knee_Pitch": 0.19,
  "Right_Ankle_Pitch": -0.09,
  "Right_Ankle_Roll": -0.07,
}


def main() -> None:
  ckpt = sys.argv[1]
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = N
  cfg.curriculum = {}
  cfg.events.pop("push_robot", None)
  agent_cfg = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  cmd = base.command_manager.get_term("ball_velocity")
  assert isinstance(cmd, BallVelocityCommand)
  robot, ball = base.scene["robot"], base.scene["ball"]
  names = robot.joint_names
  dev = base.device
  stand = robot.data.default_joint_pos[0].clone()
  if len(sys.argv) > 2:
    stand = torch.tensor(np.load(sys.argv[2])["q"], device=dev, dtype=torch.float)
  else:
    for name, value in REAL_STAND.items():
      stand[names.index(name)] = value
  j = {n: names.index(n) for n in names}
  knees = [j["Left_Knee_Pitch"], j["Right_Knee_Pitch"]]
  ankles = [j["Left_Ankle_Pitch"], j["Right_Ankle_Pitch"]]
  hips = [j["Left_Hip_Pitch"], j["Right_Hip_Pitch"]]
  rolls = [j["Left_Hip_Roll"], j["Right_Hip_Roll"]]
  ids = torch.arange(N, device=dev)

  print(f"RESULT {ckpt}")
  print(
    "RESULT start            ball     command | knee  ankle |hip roll| height "
    "toe-down | squat  fell"
  )
  for start in ("trained", "stand"):
    for hidden in (False, True):
      for speed in (0.0, 0.5):
        obs, _ = env.reset()
        if start == "stand":
          robot.write_joint_state_to_sim(
            stand.expand(N, -1).clone(), torch.zeros(N, len(names), device=dev)
          )
          pose = robot.data.root_link_pose_w.clone()
          pose[:, 2] += 0.02
          robot.write_root_link_pose_to_sim(pose, env_ids=ids)
        if hidden:
          pose = ball.data.root_link_pose_w.clone()
          rel = pose[:, :2] - robot.data.root_link_pos_w[:, :2]
          pose[:, :2] = robot.data.root_link_pos_w[:, :2] - 3.5 * rel / rel.norm(
            dim=-1, keepdim=True
          )
          ball.write_root_link_pose_to_sim(pose, env_ids=ids)
        fell = torch.zeros(N, dtype=torch.bool, device=dev)
        with torch.no_grad():
          for _ in range(int(SECONDS / base.step_dt)):
            cmd.vel_command_w[:, 0] = speed
            cmd.vel_command_w[:, 1] = 0.0
            cmd.turn_rate[:] = 0.0
            obs, _, dones, _ = env.step(policy(obs))
            fell |= dones.bool() | (robot.data.projected_gravity_b[:, 2] > -0.5)
        q = robot.data.joint_pos
        g = robot.data.projected_gravity_b
        trunk_pitch = torch.atan2(-g[:, 0], -g[:, 2])
        toe = (q[:, hips] + q[:, knees] + q[:, ankles]).mean(-1) + trunk_pitch
        knee = q[:, knees].mean(-1)
        up = ~fell

        def med(x: torch.Tensor, up: torch.Tensor = up) -> float:
          return float(x[up].median()) if up.any() else math.nan

        height = robot.data.root_link_pos_w[:, 2]
        print(
          f"RESULT {start:8s} {'hidden' if hidden else 'seen':>6s} {speed:9.1f} | "
          f"{med(knee):4.2f} {med(q[:, ankles].mean(-1)):6.2f} "
          f"{med(q[:, rolls].abs().mean(-1)):9.2f} {med(height):6.3f} "
          f"{med(toe):8.2f} | {(knee[up] > 1.2).float().mean():5.0%} "
          f"{fell.float().mean():5.0%}"
        )


if __name__ == "__main__":
  main()
