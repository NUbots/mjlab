import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

T = "Mjlab-KickStride-Flat-Booster-K1"
cfg = load_env_cfg(T, play=False)
cfg.scene.num_envs = 1024
cfg.curriculum = {}  # No gain ramp or stage changes in a test.
cfg.events["reset_from_state_bank"].params["bank_path"] = (
  "policies/state_banks/k1_dribble_bank.pt"
)
a = load_rl_cfg(T)
base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env = RslRlVecEnvWrapper(base, clip_actions=a.clip_actions)
r = load_runner_cls(T)(env, asdict(a), device="cuda:0")
r.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = r.get_inference_policy(device="cuda:0")
k = base.command_manager.get_term("ball_velocity")
robot, ball = base.scene["robot"], base.scene["ball"]
obs, _ = env.reset()
bank = torch.load("policies/state_banks/k1_dribble_bank.pt")
d = (ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]).norm(dim=-1)
env.step(torch.zeros(1024, 22, device="cuda:0")) if False else None
with torch.no_grad():
  obs, *_ = env.step(pol(obs))
rs = robot.data.root_link_vel_w[:, :2].norm(dim=-1)
bs = ball.data.root_link_vel_w[:, :2].norm(dim=-1)
moving = rs > 0.3
print(
  "RESULT after 1 step: from-bank-like (robot moving) %.2f; robot speed mean %.2f; ball speed mean %.2f; ball dist mean %.2f; root z mean %.2f"
  % (
    moving.float().mean(),
    rs.mean(),
    bs.mean(),
    d.mean(),
    robot.data.root_link_pos_w[:, 2].mean(),
  )
)
print(
  "RESULT bank means: robot speed %.2f ball speed %.2f z %.2f"
  % (
    bank["robot_root_vel"][:, :2].norm(dim=-1).mean(),
    bank["ball_root_vel"][:, :2].norm(dim=-1).mean(),
    bank["robot_root_pose"][:, 2].mean(),
  )
)
print("RESULT struck at step 1: %.3f" % k.struck.float().mean())
alive = torch.ones(1024, dtype=torch.bool, device="cuda:0")
fell = torch.zeros(1024, dtype=torch.bool, device="cuda:0")
with torch.no_grad():
  for _t in range(280):
    obs, _, dones, _ = env.step(pol(obs))
    fell |= alive & dones.bool()
    alive &= ~dones.bool()
m = moving
for name, sel in (("bank starts", m), ("standing starts", ~m)):
  s = sel & alive
  print(
    "RESULT %s: n=%d fell %.2f struck %.2f inside %.2f leg %.2f speed ratio %.2f heading err %.1f"
    % (
      name,
      sel.sum(),
      fell[sel].float().mean(),
      k.struck[s].float().mean(),
      k.inside_score[s].mean(),
      k.leg_strike[s].float().mean(),
      k.metrics["peak_speed_ratio"][s].mean(),
      k.metrics["peak_heading_error_deg"][s].mean(),
    )
  )
