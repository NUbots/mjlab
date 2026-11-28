import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

T = sys.argv[1]
cfg = load_env_cfg(T, play=True)
cfg.scene.num_envs = 512
cfg.curriculum = {}
a = load_rl_cfg(T)
base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env = RslRlVecEnvWrapper(base, clip_actions=a.clip_actions)
r = load_runner_cls(T)(env, asdict(a), device="cuda:0")
r.load(sys.argv[2], load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = r.get_inference_policy(device="cuda:0")
s = base.scene["ball_any_contact"]
robot, ball = base.scene["robot"], base.scene["ball"]
sid, _ = robot.find_sites(("left_foot", "right_foot"))
dt = base.step_dt
deep = torch.zeros(512, device="cuda:0")
peak = torch.zeros(512, device="cuda:0")
foot = torch.zeros(512, device="cuda:0")
prev = robot.data.site_pos_w[:, sid].clone()
rx = base.command_manager.get_term("ball_velocity")
obs, _ = env.reset()
with torch.no_grad():
  for _t in range(300):
    obs, *_ = env.step(pol(obs))
    site = robot.data.site_pos_w[:, sid]
    fv = ((site - prev) / dt).norm(dim=-1).max(-1).values
    prev = site.clone()
    w = (
      rx.in_redirect_window
      if hasattr(rx, "in_redirect_window")
      else torch.ones(512, dtype=torch.bool, device="cuda:0")
    )
    deep = torch.where(
      w, torch.maximum(deep, (-s.data.dist_history).flatten(1).max(-1).values), deep
    )
    sp = ball.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
    new = w & (sp > peak)
    peak = torch.where(new, sp, peak)
    foot = torch.where(new, fv, foot)
m = peak > 0.5
print(
  "RESULT ball squeezed (deepest substep, during the touch): median %.1f mm, p90 %.1f mm; ball peak speed median %.1f m/s vs faster foot %.1f m/s; ratio median %.1f, p90 %.1f"
  % (
    1000 * deep[m].median(),
    1000 * deep[m].quantile(0.9),
    peak[m].median(),
    foot[m].median(),
    (peak[m] / foot[m].clamp(min=0.3)).median(),
    (peak[m] / foot[m].clamp(min=0.3)).quantile(0.9),
  )
)
