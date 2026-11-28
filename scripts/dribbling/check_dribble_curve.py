"""Dribble straight and round steady curves; report ball losses and visibility.

Run with: uv run python scripts/dribbling/check_dribble_curve.py <dribble.pt>
MJLAB_K1_YOLO_CAMERA=1 gives the policy the Yolo-like ball input."""

import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling import mdp
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Dribble-Flat-Booster-K1"
N = 128
FLAG = []
orig = mdp.ball_camera_yolo_observation.__call__


def wrapped(self, env, **kw):
  out = orig(self, env, **kw)
  FLAG.append(out[:, 3].clone())
  return out


mdp.ball_camera_yolo_observation.__call__ = wrapped
cfg = load_env_cfg(TASK, play=True)
cfg.scene.num_envs = N
cfg.curriculum = {}
cfg.episode_length_s = 60.0
cfg.events.pop("push_robot", None)
cfg.terminations.pop("ball_out_of_reach", None)
cfg.commands["ball_velocity"].resampling_time_range = (1.0e6, 1.0e6)
cfg.commands["ball_velocity"].rel_standing_envs = 0.0
agent_cfg = load_rl_cfg(TASK)
base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
runner = load_runner_cls(TASK)(env, asdict(agent_cfg), device="cuda:0")
term = base.command_manager.get_term("ball_velocity")
robot, ball = base.scene["robot"], base.scene["ball"]
cam = base.observation_manager._group_obs_term_cfgs["actor"]
camera_cfg = [c for c in cam if "camera_cfg" in c.params][0].params["camera_cfg"]
runner.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
for speed, rate in ((0.6, 0.0), (0.6, 0.75), (0.6, -0.75), (0.6, 1.2)):
  obs, _ = env.reset()
  yaw = robot.data.heading_w.clone()
  alive = torch.ones(N, dtype=torch.bool, device="cuda:0")
  lost = torch.zeros(N, dtype=torch.bool, device="cuda:0")
  az, el, inv = [], [], []
  FLAG.clear()
  with torch.no_grad():
    for step in range(500):
      if step > 50:
        yaw = yaw + rate * base.step_dt
      d = torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)
      term.vel_command_w[:, :2] = speed * d
      obs, _, dones, _ = env.step(policy(obs))
      alive &= ~dones.bool()
      rel = ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]
      lost |= rel.norm(dim=-1) > 1.0
      if step > 100:
        pc, _ = mdp.ball_in_camera_frame(base, camera_cfg, (0.06, 0.0, 0.07))
        ok = alive & ~lost
        a = torch.rad2deg(torch.atan2(pc[:, 1], pc[:, 0]))[ok]
        e = torch.rad2deg(torch.atan2(pc[:, 2], pc[:, 0].clamp(min=1e-6)))[ok]
        az.append(a)
        el.append(e)
        inv.append(((a.abs() < 53.1) & (e.abs() < 47.5)).float())
  f = torch.stack(FLAG[101:]) if FLAG else torch.zeros(1)
  az, el, inv = torch.cat(az), torch.cat(el), torch.cat(inv)
  print(
    f"RESULT speed {speed} rate {rate:+.2f}: fell {1 - alive.float().mean():.0%} "
    f"lost {lost.float().mean():.0%} | true ball in view {inv.mean():.0%}, "
    f"azimuth mean {az.mean():+.0f} |p95| {az.abs().quantile(0.95):.0f} deg, "
    f"elevation mean {el.mean():+.0f} p05 {el.quantile(0.05):.0f} deg | "
    f"seen flag {f.mean():.0%}"
  )
