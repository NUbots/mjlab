"""Record mid-walk states from the external walk policy, for skill chaining.

The receive-on-the-move task (``Mjlab-ReceiveWalk-Flat-Booster-K1``) starts
most episodes from these. The robot is given the walk policy's PD gains while
recording; the states themselves (joint angles and speeds, body pose and
velocity) do not depend on gains.

Run with:
  uv run python scripts/dribbling/collect_walk_bank.py [walk.onnx]
"""

import sys
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.dribbling.config.booster_k1.receive_env_cfgs import WALK_BANK_PATH
from mjlab.tasks.registry import load_env_cfg

sys.path.insert(0, str(Path(__file__).parent))
from walk_onnx import WalkPolicy, walk_env_cfg  # noqa: E402

DEFAULT_ONNX = "policies/k1_walk_booster_mjlab/booster_mjlab_walk.onnx"
NUM_ENVS = 1024
WARMUP_STEPS = 100
SNAPSHOT_EVERY = 23
SNAPSHOTS = 40
# Forward speeds only: in this repo's simulation the policy tracks forward
# commands closely but barely responds to sideways or turning commands.
SPEED_RANGE = (0.0, 1.0)
RESAMPLE_STEPS = 150


def main() -> None:
  onnx_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ONNX
  cfg = load_env_cfg("Mjlab-Dribble-Flat-Booster-K1", play=True)
  cfg.scene.num_envs = NUM_ENVS
  cfg.curriculum = {}
  cfg.episode_length_s = 60.0
  cfg.terminations.pop("ball_out_of_reach", None)
  cfg.events.pop("push_robot", None)
  # Keep the ball out of the way.
  cfg.events["reset_robot_and_ball"].params["ball_distance_range"] = (30.0, 30.0)
  cfg = walk_env_cfg(cfg, onnx_path)
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env.reset()
  policy = WalkPolicy(onnx_path, env)
  robot = env.scene["robot"]
  origins = env.scene.env_origins
  twist = torch.zeros(NUM_ENVS, 3, device=env.device)
  bank: dict[str, list[torch.Tensor]] = {}
  with torch.no_grad():
    for step in range(WARMUP_STEPS + SNAPSHOT_EVERY * SNAPSHOTS):
      if step % RESAMPLE_STEPS == 0:
        twist[:, 0] = torch.empty(NUM_ENVS, device=env.device).uniform_(*SPEED_RANGE)
      _, _, terminated, truncated, _ = env.step(policy(twist))
      done = terminated | truncated
      if done.any():
        policy.reset(done.nonzero().flatten())
      if step < WARMUP_STEPS or (step - WARMUP_STEPS) % SNAPSHOT_EVERY:
        continue
      pose = robot.data.root_link_pose_w.clone()
      pose[:, :3] -= origins
      pose[:, :2] = 0.0
      keep = (robot.data.projected_gravity_b[:, 2] < -0.9) & (
        env.episode_length_buf > WARMUP_STEPS
      )
      snapshot = {
        "robot_root_pose": pose,
        "robot_root_vel": robot.data.root_link_vel_w.clone(),
        "joint_pos": robot.data.joint_pos.clone(),
        "joint_vel": robot.data.joint_vel.clone(),
      }
      for key, value in snapshot.items():
        bank.setdefault(key, []).append(value[keep].cpu())
  stacked = {key: torch.cat(values) for key, values in bank.items()}
  out = Path(WALK_BANK_PATH)
  out.parent.mkdir(parents=True, exist_ok=True)
  torch.save({**stacked, "source": onnx_path}, out)
  speed = stacked["robot_root_vel"][:, :2].norm(dim=-1)
  print(f"Saved {len(speed)} walking states to {out}")
  print(
    f"robot speed mean {speed.mean():.2f}, max {speed.max():.2f} m/s; standing "
    f"(<0.1 m/s) {(speed < 0.1).float().mean():.0%}; pelvis height mean "
    f"{stacked['robot_root_pose'][:, 2].mean():.2f} m"
  )
  env.close()


if __name__ == "__main__":
  main()
