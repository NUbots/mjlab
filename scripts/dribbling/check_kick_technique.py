"""Check the kick task's inside-of-foot scoring.

1. Physics: a ball rolled into each toe is attributed to that foot.
2. Maths: for each foot, a ball leaving along the foot's medial axis scores
   as inside-of-foot, one leaving along its long axis as a toe punt, and one
   leaving off the outside scores zero.

Run with: uv run python scripts/dribbling/check_kick_technique.py
"""

import math

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.dribbling.config.booster_k1.kick_env_cfgs import (
  booster_k1_kick_env_cfg,
)
from mjlab.tasks.dribbling.mdp import KickCommand


def main() -> None:
  cfg = booster_k1_kick_env_cfg(play=True)
  cfg.scene.num_envs = 2
  cfg.events.pop("push_robot", None)
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env.reset()
  robot, ball = env.scene["robot"], env.scene["ball"]
  kick = env.command_manager.get_term("ball_velocity")
  assert isinstance(kick, KickCommand)
  zero = torch.zeros(2, env.action_manager.total_action_dim, device=env.device)
  ids = torch.arange(2, device=env.device)
  for _ in range(5):
    env.step(zero)

  # Env 0: ball into the left toe. Env 1: ball into the right toe.
  site_ids, _ = robot.find_sites(("left_foot", "right_foot"))
  feet = robot.data.site_pos_w[:, site_ids]  # [2, 2, 3]
  yaw = robot.data.heading_w
  fwd = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
  target = torch.stack([feet[0, 0, :2], feet[1, 1, :2]])
  pose = ball.data.root_link_pose_w.clone()
  pose[:, :2] = target + 0.35 * fwd
  ball.write_root_link_pose_to_sim(pose, env_ids=ids)
  vel = torch.zeros(2, 6, device=env.device)
  vel[:, :2] = -1.5 * fwd
  ball.write_root_link_velocity_to_sim(vel, env_ids=ids)
  for _ in range(25):
    env.step(zero)
  print(
    f"[toe]  last foot to touch: env0={kick.last_foot[0].item()} (want 0 = left)"
    f" env1={kick.last_foot[1].item()} (want 1 = right)"
  )

  # Maths: synthetic ball directions relative to each foot's yaw.
  quat = robot.data.body_link_quat_w[:, kick._foot_body_ids]
  foot_yaw = torch.atan2(
    2.0 * (quat[..., 0] * quat[..., 3] + quat[..., 1] * quat[..., 2]),
    1.0 - 2.0 * (quat[..., 2] ** 2 + quat[..., 3] ** 2),
  )
  print(
    f"[yaw]  robot {math.degrees(yaw[0]):.0f}, left foot "
    f"{math.degrees(foot_yaw[0, 0]):.0f}, right foot "
    f"{math.degrees(foot_yaw[0, 1]):.0f} deg (feet should match the robot)"
  )
  kick.vel_command_w[:, :2] = torch.tensor([2.0, 0.0], device=env.device)
  cases = (
    ("toe punt", 0.0),
    ("inside 45", 45.0),
    ("inside 90", 90.0),
    ("outside 90", -90.0),
  )
  for foot, name in enumerate(("left", "right")):
    for label, medial_deg in cases:
      # Medial is clockwise (-y) for the left foot, anticlockwise for the right.
      sign = -1.0 if foot == 0 else 1.0
      ang = foot_yaw[:, foot] + sign * math.radians(medial_deg)
      v = 2.0 * torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
      # Stop the live sensors overwriting the foot we are testing.
      kick.last_foot[:] = foot
      saved = kick.cfg.foot_force_threshold
      kick.cfg.foot_force_threshold = 1.0e9
      new = torch.ones(2, dtype=torch.bool, device=env.device)
      kick._update_technique(new, v, v.norm(dim=-1))
      kick.cfg.foot_force_threshold = saved
      print(
        f"[{name:5s}] {label:10s} inside={kick.inside_score[0].item():.2f} "
        f"reward share={kick.technique[0].item():.2f}"
      )
  kick.vel_command_w[:, :2] = torch.tensor([4.5, 0.0], device=env.device)
  v = 4.5 * torch.stack([torch.cos(foot_yaw[:, 1]), torch.sin(foot_yaw[:, 1])], dim=-1)
  kick.last_foot[:] = 1
  kick.cfg.foot_force_threshold = 1.0e9
  kick._update_technique(new, v, v.norm(dim=-1))
  print(f"[power] toe punt at 4.5 m/s: reward share={kick.technique[0].item():.2f}")
  env.close()


if __name__ == "__main__":
  main()
