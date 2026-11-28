import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

T = "Mjlab-ReceiveWalk-Flat-Booster-K1"
cfg = load_env_cfg(T, play=True)
cfg.scene.num_envs = 1024
cfg.curriculum = {}
a = load_rl_cfg(T)
base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env = RslRlVecEnvWrapper(base, clip_actions=a.clip_actions)
r = load_runner_cls(T)(env, asdict(a), device="cuda:0")
r.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = r.get_inference_policy(device="cuda:0")
rx = base.command_manager.get_term("ball_velocity")
robot = base.scene["robot"]
obs, _ = env.reset()
with torch.no_grad():
  obs, *_ = env.step(pol(obs))
speed0 = robot.data.root_link_vel_w[:, :2].norm(dim=-1)
walking = speed0 > 0.25
print(
  "RESULT at start: robot speed mean %.2f; walking starts %.0f%%; ball distance mean %.2f m; pelvis %.2f"
  % (
    speed0.mean(),
    100 * walking.float().mean(),
    rx.ball_pos_b[:, :2].norm(dim=-1).mean(),
    robot.data.root_link_pos_w[:, 2].mean(),
  )
)
alive = torch.ones(1024, dtype=torch.bool, device="cuda:0")
with torch.no_grad():
  for _t in range(int(base.max_episode_length) - 6):
    obs, _, d, _ = env.step(pol(obs))
    alive &= ~d.bool()
for name, sel in (("walking starts", walking), ("standing starts", ~walking)):
  ok = sel & alive
  t_ = ok & (rx.touch_count > 0)
  print(
    "RESULT %s (n=%d): fell %.0f%%, foot touched %.0f%%, trapped and held %.0f%%, shin/knee %.0f%%, first touch clearly inside %.0f%%"
    % (
      name,
      sel.sum(),
      100 * (sel & ~alive).float().sum() / sel.float().sum(),
      100 * t_.float().sum() / max(ok.float().sum(), 1),
      100 * rx.settled[ok].float().mean(),
      100 * rx.leg_touch[ok].float().mean(),
      100 * (rx.first_medial[t_] > 0.7).float().mean(),
    )
  )
