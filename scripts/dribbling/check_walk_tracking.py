"""How well an external walk ONNX tracks twist commands in this repo's K1.

Each command (vx, vy, wz) is held for 8 s on 256 robots; the tracked
velocity is averaged over the last 5 s. The ball is parked out of the way.

Run with:
  uv run python scripts/dribbling/check_walk_tracking.py <walk.onnx> [--own-gains] [--no-delay]

``--own-gains`` gives the robot the gains in the ONNX metadata (as the old walk
needs); otherwise the robot keeps the ball skills' gains and actuator delay.
"""

import sys
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

sys.path.insert(0, str(Path(__file__).parent))
from walk_onnx import WalkPolicy, walk_env_cfg  # noqa: E402

COMMANDS = [
  # The same commands as check_own_walk.py, so the two walks compare directly.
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
HOLD_S, MEASURE_S = 8.0, 5.0


def main() -> None:
  onnx_path = sys.argv[1]
  own_gains = "--own-gains" in sys.argv
  cfg = load_env_cfg("Mjlab-Dribble-Flat-Booster-K1", play=True)
  cfg.scene.num_envs = 256
  cfg.curriculum = {}
  cfg.episode_length_s = 100.0
  cfg.events.pop("push_robot", None)
  for name in list(cfg.terminations):
    if name not in ("fell_over", "time_out"):
      cfg.terminations.pop(name)
  if own_gains:
    cfg = walk_env_cfg(cfg, onnx_path)
  elif "--no-delay" in sys.argv:
    cfg = walk_env_cfg(cfg, onnx_path)  # Same gains here; this only removes delay.
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  walk = WalkPolicy(onnx_path, env)
  robot, ball = env.scene["robot"], env.scene["ball"]
  n, dev = env.num_envs, env.device
  print(f"Walk: {onnx_path}  gains: {'own' if own_gains else 'ball-skill'}")
  print("  command (vx, vy, wz)   ->  tracked vx    vy    wz   fell")
  for cmd in COMMANDS:
    env.reset()
    walk.reset(torch.arange(n, device=dev))
    pose = ball.data.root_link_pose_w.clone()
    pose[:, :2] += 50.0
    ball.write_root_link_pose_to_sim(pose)
    twist = torch.tensor(cmd, device=dev).expand(n, 3).contiguous()
    fell = torch.zeros(n, dtype=torch.bool, device=dev)
    acc = torch.zeros(n, 3, device=dev)
    steps = int(HOLD_S / env.step_dt)
    meas = int(MEASURE_S / env.step_dt)
    with torch.no_grad():
      for i in range(steps):
        _, _, term, _, _ = env.step(walk(twist))
        fell |= term.bool()
        if i >= steps - meas:
          v = robot.data.root_link_lin_vel_b[:, :2]
          w = robot.data.root_link_ang_vel_b[:, 2:3]
          acc += torch.cat([v, w], dim=-1)
    ok = ~fell
    mean = (acc[ok] / meas).mean(dim=0) if ok.any() else torch.full((3,), float("nan"))
    print(
      f"  ({cmd[0]:+.1f}, {cmd[1]:+.1f}, {cmd[2]:+.1f})      ->  "
      f"{mean[0]:+.2f}  {mean[1]:+.2f}  {mean[2]:+.2f}  {fell.float().mean():.0%}"
    )
  env.close()


if __name__ == "__main__":
  main()
