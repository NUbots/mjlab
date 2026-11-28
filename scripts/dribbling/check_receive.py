"""Measure how a receive checkpoint takes a pass.

Reports, over 1,024 passes: how often the ball is touched, trapped and
missed; what touches it (foot or shin/knee) and with which part of the foot;
left/right balance; pelvis height; and peak arm joint speeds.

Run with: uv run python scripts/dribbling/check_receive.py [checkpoint.pt]
"""

import sys
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp import ReceiveCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Receive-Flat-Booster-K1"


def main() -> None:
  if len(sys.argv) > 1:
    ckpt = Path(sys.argv[1])
  else:
    ckpt = max(
      Path("logs/rsl_rl/k1_receive").glob("*/model_*.pt"),
      key=lambda p: p.stat().st_mtime,
    )
  device = "cuda:0"
  # The training config's first stage unless "play" is given (third stage).
  play = len(sys.argv) > 2 and sys.argv[2] == "play"
  env_cfg = load_env_cfg(TASK, play=play)
  env_cfg.scene.num_envs = 1024
  env_cfg.curriculum = {}
  print(f"Checkpoint: {ckpt} ({'play' if play else 'first'} stage)")
  agent_cfg = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  robot = base.scene["robot"]
  rx = base.command_manager.get_term("ball_velocity")
  assert isinstance(rx, ReceiveCommand)
  cfg = rx.cfg
  assert cfg.dribble_foot_sensors is not None and cfg.dribble_leg_sensor is not None
  arm_ids, _ = robot.find_joints((r".*(Shoulder|Elbow).*",))
  head_ids, _ = robot.find_joints((r".*[Hh]ead.*",))

  n = base.num_envs
  obs, _ = env.reset()
  alive = torch.ones(n, dtype=torch.bool, device=device)
  first_foot = torch.full((n,), -1, device=device)
  foot_steps = torch.zeros(n, 2, device=device)
  leg_steps = torch.zeros(n, device=device)
  arm_peak = torch.zeros(n, device=device)
  head_peak = torch.zeros(n, device=device)
  height = 0.0
  steps = int(base.max_episode_length) - 5
  with torch.no_grad():
    for _ in range(steps):
      obs, _, dones, _ = env.step(policy(obs))
      alive &= ~dones.bool()
      force = torch.stack(
        [rx._sensor_force(name) for name in cfg.dribble_foot_sensors], dim=-1
      )
      on = force > cfg.touch_force_threshold
      foot_steps += (on & alive[:, None]).float()
      leg = rx._sensor_force(cfg.dribble_leg_sensor) > cfg.touch_force_threshold
      leg_steps += (leg & alive).float()
      started = alive & (first_foot < 0) & on.any(dim=-1)
      first_foot = torch.where(started, force.argmax(dim=-1), first_foot)
      vel = robot.data.joint_vel
      arm_peak = torch.maximum(arm_peak, vel[:, arm_ids].abs().max(dim=-1).values)
      head_peak = torch.maximum(head_peak, vel[:, head_ids].abs().max(dim=-1).values)
      height += robot.data.root_link_pos_w[alive, 2].mean().item() / steps

  ok = alive
  touched = ok & (rx.touch_count > 0)
  foot_total = foot_steps[ok].sum()
  leg_total = leg_steps[ok].sum()
  contact = (foot_total + leg_total).clamp(min=1.0)
  print(f"Stayed up: {ok.float().mean():.0%} of {n}")
  print(
    f"Foot touched the ball: {touched.float().sum() / ok.float().sum():.0%}; "
    f"trapped and held: {rx.settled[ok].float().mean():.0%}; "
    f"touches per pass {rx.touch_count[touched].float().mean():.1f}"
  )
  print(
    f"Contact steps: foot {foot_total / contact:.0%}, shin/knee "
    f"{leg_total / contact:.0%}; passes with any shin/knee contact "
    f"{(leg_steps[ok] > 0).float().mean():.0%}"
  )
  fm = rx.first_medial[touched]
  print(
    f"First touch, inside-of-foot score: mean {fm.mean():.2f}; clearly inside "
    f"(>0.7) {(fm > 0.7).float().mean():.0%}; toe or outside (<0.3) "
    f"{(fm < 0.3).float().mean():.0%}"
  )
  left = (first_foot[touched] == 0).float().mean()
  print(f"First touch foot: left {left:.0%}, right {1 - left:.0%}")
  # Mirror symmetry: a ball arriving on the left should go to the mirrored foot.
  print(
    f"Pelvis height {height:.3f} m; peak arm joint speed mean "
    f"{arm_peak[ok].mean():.1f}, p95 {arm_peak[ok].quantile(0.95):.1f} rad/s; "
    f"peak head joint speed mean {head_peak[ok].mean():.1f} rad/s"
  )
  env.close()


if __name__ == "__main__":
  main()
