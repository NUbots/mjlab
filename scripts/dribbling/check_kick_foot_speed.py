import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

T = "Mjlab-Kick-Flat-Booster-K1"
lo, hi = float(sys.argv[2]), float(sys.argv[3])
cfg = load_env_cfg(T, play=True)
cfg.scene.num_envs = 1024
cfg.curriculum = {}
cfg.commands["ball_velocity"].speed_range = (lo, hi)
a = load_rl_cfg(T)
base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env = RslRlVecEnvWrapper(base, clip_actions=a.clip_actions)
r = load_runner_cls(T)(env, asdict(a), device="cuda:0")
r.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = r.get_inference_policy(device="cuda:0")
robot, ball = base.scene["robot"], base.scene["ball"]
sid, _ = robot.find_sites(("left_foot", "right_foot"))
dt = base.step_dt
n = 1024
prev_site = robot.data.site_pos_w[:, sid].clone()
prev_bv = torch.zeros(n, 3, device="cuda:0")
peak = torch.zeros(n, device="cuda:0")
foot_at = torch.zeros(n, device="cuda:0")
dz_at = torch.zeros(n, device="cuda:0")
footz = torch.zeros(n, device="cuda:0")
jump = torch.zeros(n, device="cuda:0")
obs, _ = env.reset()
with torch.no_grad():
  for _t in range(200):
    obs, *_ = env.step(pol(obs))
    site = robot.data.site_pos_w[:, sid]
    fv = (site - prev_site) / dt
    prev_site = site.clone()
    bv = ball.data.root_link_lin_vel_w
    sp = bv[:, :2].norm(dim=-1)
    gain = (bv - prev_bv).norm(dim=-1)
    prev_bv = bv.clone()
    d = (site[:, :, :2] - ball.data.root_link_pos_w[:, None, :2]).norm(dim=-1)
    k = d.argmin(-1)
    rows = torch.arange(n, device="cuda:0")
    new = sp > peak
    peak = torch.where(new, sp, peak)
    foot_at = torch.where(new, fv[rows, k].norm(dim=-1), foot_at)
    footz = torch.where(new, site[rows, k, 2], footz)
    jump = torch.maximum(jump, gain)
order = peak.argsort(descending=True)
for name, idx in (("top 5%", order[:51]), ("middle", order[400:600])):
  print(
    "RESULT %s kicks: ball ground speed %.1f m/s, striking foot speed %.1f m/s, foot height %.3f m, biggest one-step ball velocity change %.1f m/s"
    % (name, peak[idx].mean(), foot_at[idx].mean(), footz[idx].mean(), jump[idx].mean())
  )
