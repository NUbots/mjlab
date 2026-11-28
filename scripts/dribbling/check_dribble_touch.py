"""Measure what a dribbling checkpoint touches the ball with.

Counts control steps with a foot on the ball and with a shin or knee on the
ball, and reports the robot's pelvis height (a crouch goes with knee
dribbling).

Run with: uv run python scripts/dribbling/check_dribble_touch.py <checkpoint.pt>...
"""

import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp import BallVelocityCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Dribble-Flat-Booster-K1"


def main() -> None:
  device = "cuda:0"
  env_cfg = load_env_cfg(TASK, play=True)
  env_cfg.scene.num_envs = 512
  agent_cfg = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  robot = base.scene["robot"]
  term = base.command_manager.get_term("ball_velocity")
  assert isinstance(term, BallVelocityCommand)
  cfg = term.cfg
  assert cfg.dribble_leg_sensor is not None and cfg.dribble_foot_sensors is not None

  for ckpt in sys.argv[1:]:
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    obs, _ = env.reset()
    counts = torch.zeros(4, device=device)  # foot, leg, leg-flag steps, steps
    height = 0.0
    along = 0.0
    with torch.no_grad():
      for step in range(500):
        obs, _, _, _ = env.step(policy(obs))
        if step < 100:
          continue
        leg = term._sensor_force(cfg.dribble_leg_sensor) > cfg.touch_force_threshold
        foot = torch.zeros_like(leg)
        for name in cfg.dribble_foot_sensors:
          foot |= term._sensor_force(name) > cfg.touch_force_threshold
        counts[0] += foot.sum()
        counts[1] += leg.sum()
        counts[2] += term.leg_touch.sum()
        counts[3] += leg.numel()
        height += robot.data.root_link_pos_w[:, 2].mean().item() / 400
        cmd = term.command[:, :2]
        direction = cmd / cmd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ball_vel = base.scene["ball"].data.root_link_lin_vel_w[:, :2]
        along += (ball_vel * direction).sum(dim=-1).mean().item() / 400
    foot_n, leg_n, flag_n, total = counts.tolist()
    touches = max(foot_n + leg_n, 1.0)
    print(
      f"RESULT {ckpt}\\n  touch steps: foot {foot_n / touches:.0%}, shin/knee "
      f"{leg_n / touches:.0%}; time with a leg as last touch {flag_n / total:.0%}; "
      f"pelvis height {height:.3f} m; ball speed along command {along:.2f} m/s"
    )
  env.close()


if __name__ == "__main__":
  main()
