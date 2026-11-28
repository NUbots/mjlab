import math
import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

T = "Mjlab-Receive-Flat-Booster-K1"
lo, hi = float(sys.argv[2]), float(sys.argv[3])
cfg = load_env_cfg(T, play=True)
cfg.scene.num_envs = 1024
cfg.curriculum = {}
p = cfg.events["launch_pass"].params
p["bearing_range"] = (math.radians(lo), math.radians(hi))
p["distance_range"] = (2.0, 3.0)
p["offset_range"] = (-0.2, 0.2)
p["arrival_speed_range"] = (1.5, 2.5)
a = load_rl_cfg(T)
base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env = RslRlVecEnvWrapper(base, clip_actions=a.clip_actions)
r = load_runner_cls(T)(env, asdict(a), device="cuda:0")
r.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = r.get_inference_policy(device="cuda:0")
rx = base.command_manager.get_term("ball_velocity")
obs, _ = env.reset()
alive = torch.ones(1024, dtype=torch.bool, device="cuda:0")
seen0 = None
with torch.no_grad():
  for t in range(int(base.max_episode_length) - 6):
    obs, _, d, _ = env.step(pol(obs))
    alive &= ~d.bool()
    if t == 0:
      seen0 = (rx.blind_steps == 0).float().mean().item()
ok = alive
print(
  "RESULT pass from %3.0f..%3.0f deg (one side; mirrored policy): ball in view at start %.0f%%, trapped and held %.0f%%, fell %.0f%%"
  % (
    lo,
    hi,
    100 * seen0,
    100 * rx.settled[ok].float().mean(),
    100 * (~alive).float().mean(),
  )
)
