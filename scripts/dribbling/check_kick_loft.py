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
print("RESULT actuators", type(base.scene["robot"].actuators[0]).__name__)
r = load_runner_cls(T)(env, asdict(a), device="cuda:0")
r.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = r.get_inference_policy(device="cuda:0")
robot, ball = base.scene["robot"], base.scene["ball"]
sid, _ = robot.find_sites(("left_foot", "right_foot"))
jn = list(robot.joint_names)
legs = [i for i, n in enumerate(jn) if any(k in n for k in ("Hip", "Knee", "Ankle"))]
obs, _ = env.reset()
n = 1024
pxy = torch.zeros(n, device="cuda:0")
pz = torch.zeros(n, device="cuda:0")
ph = torch.zeros(n, device="cuda:0")
fs = torch.zeros(n, device="cuda:0")
jv = torch.zeros(n, device="cuda:0")
with torch.no_grad():
  for _t in range(200):
    obs, *_ = env.step(pol(obs))
    v = ball.data.root_link_lin_vel_w
    pxy = torch.maximum(pxy, v[:, :2].norm(dim=-1))
    pz = torch.maximum(pz, v[:, 2])
    ph = torch.maximum(ph, ball.data.root_link_pos_w[:, 2] - 0.0785)
    fv = robot.data.body_link_lin_vel_w if False else None
    jv = torch.maximum(jv, robot.data.joint_vel[:, legs].abs().max(dim=-1).values)
print(
  "RESULT cmd %.1f-%.1f: peak ground speed mean %.2f p95 %.2f; peak upward speed mean %.2f p95 %.2f m/s; peak height mean %.2f p95 %.2f m; peak leg joint speed mean %.1f max %.1f rad/s"
  % (
    lo,
    hi,
    pxy.mean(),
    pxy.quantile(0.95),
    pz.mean(),
    pz.quantile(0.95),
    ph.mean(),
    ph.quantile(0.95),
    jv.mean(),
    jv.max(),
  )
)
