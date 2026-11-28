"""Twist tracking of our own walk (``Mjlab-Walk-Flat-Booster-K1``) checkpoints.

Each command (vx, vy, wz) is held for 8 s on 256 robots (no pushes); the
tracked velocity is averaged over the last 5 s of the robots that stayed up.
Also reports falls and how far the elbows sit from the arms-down pose.

Run with:
  uv run python scripts/dribbling/check_own_walk.py <ckpt.pt>...

For the agile walk on the ball skills' interface, set
WALK_TASK=Mjlab-WalkBall-Flat-Booster-K1 (adds its faster commands).
"""

import os
import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.mdp import UniformVelocityCommand

TASK = os.environ.get("WALK_TASK", "Mjlab-Walk-Flat-Booster-K1")
COMMANDS = [
  (0.0, 0.0, 0.0),
  (0.3, 0.0, 0.0),
  (0.6, 0.0, 0.0),
  (1.0, 0.0, 0.0),
  (1.4, 0.0, 0.0),
  (-0.3, 0.0, 0.0),
  (-0.6, 0.0, 0.0),
  (0.0, 0.3, 0.0),
  (0.0, -0.3, 0.0),
  (0.0, 0.5, 0.0),
  (0.4, 0.3, 0.0),
  (0.0, 0.0, 0.8),
  (0.0, 0.0, -1.3),
  (0.5, 0.0, 0.5),
]
if TASK == "Mjlab-WalkBall-Flat-Booster-K1":
  COMMANDS += [
    (1.8, 0.0, 0.0),
    (-1.0, 0.0, 0.0),
    (0.0, 0.8, 0.0),
    (0.0, 0.0, 2.0),
    (0.0, 0.0, -2.5),
    (1.0, 0.0, 1.5),
    (0.8, 0.5, 0.0),
  ]
N = 256
HOLD_S, MEASURE_S = 8.0, 5.0


def main() -> None:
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
  twist = base.command_manager.get_term("twist")
  assert isinstance(twist, UniformVelocityCommand)
  robot = base.scene["robot"]
  elbows = [i for i, n in enumerate(robot.joint_names) if "Elbow" in n]
  dev = base.device
  for ckpt in sys.argv[1:]:
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=dev)
    policy = runner.get_inference_policy(device=dev)
    print(f"RESULT {ckpt}")
    print("RESULT   command (vx, vy, wz) -> tracked vx    vy    wz | fell | elbows")
    for cmd in COMMANDS:
      obs, _ = env.reset()
      target = torch.tensor(cmd, device=dev).expand(N, 3)
      fell = torch.zeros(N, dtype=torch.bool, device=dev)
      acc = torch.zeros(N, 3, device=dev)
      elbow = torch.zeros(N, device=dev)
      steps = int(HOLD_S / base.step_dt)
      meas = int(MEASURE_S / base.step_dt)
      with torch.no_grad():
        for i in range(steps):
          twist.is_heading_env[:] = False
          twist.is_standing_env[:] = False
          twist.is_world_env[:] = False
          twist.vel_command_b[:] = target
          obs, _, dones, _ = env.step(policy(obs))
          fell |= dones.bool()
          if i >= steps - meas:
            v = robot.data.root_link_lin_vel_b[:, :2]
            w = robot.data.root_link_ang_vel_b[:, 2:3]
            acc += torch.cat([v, w], dim=-1)
            off = robot.data.joint_pos - robot.data.default_joint_pos
            elbow += off[:, elbows].abs().mean(dim=-1)
      ok = ~fell
      mean = (acc[ok] / meas).mean(dim=0) if ok.any() else torch.full((3,), torch.nan)
      arm = (elbow[ok] / meas).mean() if ok.any() else torch.tensor(torch.nan)
      print(
        f"RESULT   ({cmd[0]:+.1f}, {cmd[1]:+.1f}, {cmd[2]:+.1f})     -> "
        f"{mean[0]:+.2f}  {mean[1]:+.2f}  {mean[2]:+.2f} | "
        f"{fell.float().mean():4.0%} | {arm:.2f} rad"
      )
  env.close()


if __name__ == "__main__":
  main()
