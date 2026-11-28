"""How hard a kick squeezes the ball into the ground, by ball speed.

Run with: uv run python scripts/dribbling/check_kick_pinch.py <kick.pt> [lo hi]
"""

import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

T = "Mjlab-Kick-Flat-Booster-K1"
cfg = load_env_cfg(T, play=True)
cfg.scene.num_envs = 512
cfg.curriculum = {}
lo, hi = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (8.0, 10.0)
cfg.commands["ball_velocity"].speed_range = (lo, hi)
a = load_rl_cfg(T)
base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env = RslRlVecEnvWrapper(base, clip_actions=a.clip_actions)
r = load_runner_cls(T)(env, asdict(a), device="cuda:0")
r.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = r.get_inference_policy(device="cuda:0")
robot, ball = base.scene["robot"], base.scene["ball"]
R = 0.0785
n = 512
minz = torch.full((n,), 1.0, device="cuda:0")
peak = torch.zeros(n, device="cuda:0")
zprev = torch.full((n,), R, device="cuda:0")
z_before = torch.zeros(n, device="cuda:0")
sens = [base.scene[s] for s in ("left_foot_ball_contact", "right_foot_ball_contact")]
fmax = torch.zeros(n, device="cuda:0")
obs, _ = env.reset()
with torch.no_grad():
  for _t in range(200):
    obs, *_ = env.step(pol(obs))
    z = ball.data.root_link_pos_w[:, 2]
    sp = ball.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
    f = (
      torch.stack(
        [s.data.force_history.norm(dim=-1).flatten(1).max(-1).values for s in sens], -1
      )
      .max(-1)
      .values
    )
    new = sp > peak + 0.5
    z_before = torch.where(new, zprev, z_before)
    peak = torch.maximum(peak, sp)
    minz = torch.minimum(minz, z)
    fmax = torch.maximum(fmax, f)
    zprev = z
o = peak.argsort(descending=True)
for name, idx in (
  ("top 5%", o[:26]),
  ("middle", o[200:300]),
  ("slowest 20%", o[-100:]),
):
  print(
    "RESULT %s: ball speed %.1f m/s; lowest ball centre %.4f m (radius %.4f, so pressed %.1f mm into the ground); peak foot-ball force %.0f N"
    % (
      name,
      peak[idx].mean(),
      minz[idx].mean(),
      R,
      1000 * (R - minz[idx].mean()),
      fmax[idx].mean(),
    )
  )
