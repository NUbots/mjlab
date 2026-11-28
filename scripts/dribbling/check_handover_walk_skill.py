"""Hand-over: walking, then a first-touch skill, with the gain switch.

The robot walks forward under the external walk policy (its own gains); a
pass is rolled at it and, in the same step, control and gains switch to the
skill policy, which is commanded to send the ball within +-90 deg of the
direction the pass came from at the given speed range.

Run with:
  uv run python scripts/dribbling/check_handover_walk_skill.py <task> <skill.pt> lo hi
"""

import math
import sys
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling import mdp
from mjlab.tasks.dribbling.mdp import ReceiveCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

sys.path.insert(0, str(Path(__file__).parent))
from demo_walk_receive import WALK_ONNX, Gains  # noqa: E402
from walk_onnx import WalkPolicy  # noqa: E402

WALK_S = 3.0


def main() -> None:
  task, ckpt, lo, hi = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = 512
  cfg.curriculum = {}
  cfg.episode_length_s = 20.0
  cfg.events.pop("push_robot", None)
  cfg.events.pop("reset_from_walk_bank", None)
  launch = cfg.events.pop("launch_pass").params
  launch = {k: v for k, v in launch.items()}
  reset = cfg.events["reset_robot_and_ball"].params
  reset["ball_distance_range"] = (9.0, 9.0)
  reset["ball_bearing_range"] = (1.2, 1.2)
  agent_cfg = load_rl_cfg(task)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  skill = runner.get_inference_policy(device="cuda:0")
  walk = WalkPolicy(WALK_ONNX, base)
  gains = Gains(base)
  rx = base.command_manager.get_term("ball_velocity")
  assert isinstance(rx, ReceiveCommand)
  robot, ball = base.scene["robot"], base.scene["ball"]
  n, dev = base.num_envs, base.device
  ids = torch.arange(n, device=dev)
  obs, _ = env.reset()
  gains.use(walk=True)
  twist = torch.zeros(n, 3, device=dev)
  twist[:, 0] = torch.empty(n, device=dev).uniform_(0.3, 0.9)
  alive = torch.ones(n, dtype=torch.bool, device=dev)
  with torch.no_grad():
    for _ in range(int(WALK_S / base.step_dt)):
      obs, _, dones, _ = env.step(walk(twist))
      alive &= ~dones.bool()
    walk_speed = robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
    mdp.launch_pass(base, ids, **launch)
    vel = ball.data.data.qvel[:, ball.data.indexing.free_joint_v_adr[:2]]
    back = torch.atan2(-vel[:, 1], -vel[:, 0])
    ang = back + torch.empty(n, device=dev).uniform_(-math.pi / 2, math.pi / 2)
    speed = torch.empty(n, device=dev).uniform_(lo, hi)
    cmd = torch.stack([speed * torch.cos(ang), speed * torch.sin(ang)], dim=-1)
    rx.first_touch_steps[:] = -1
    rx.touch_count[:] = 0
    gains.use(walk=False)
    after_vel = torch.full((n, 2), float("nan"), device=dev)
    for _ in range(int(6.0 / base.step_dt)):
      rx.vel_command_w[:, :2] = cmd
      obs, _, dones, _ = env.step(skill(obs))
      alive &= ~dones.bool()
      at = alive & (rx.first_touch_steps == int(0.3 / base.step_dt))
      after_vel = torch.where(
        at[:, None], ball.data.root_link_lin_vel_w[:, :2], after_vel
      )
  ok = alive & ~torch.isnan(after_vel[:, 0])
  a2 = torch.atan2(after_vel[:, 1], after_vel[:, 0]) - torch.atan2(cmd[:, 1], cmd[:, 0])
  err = torch.rad2deg(torch.atan2(torch.sin(a2), torch.cos(a2))).abs()
  print(
    f"RESULT walk -> {task} ({ckpt}); walking at {walk_speed.mean():.2f} m/s at the pass"
  )
  print(
    f"RESULT fell {(~alive).float().mean():.0%}; touched and measured "
    f"{ok.float().mean():.0%}; heading error median {err[ok].median():.1f} deg, within "
    f"20 deg {(err[ok] < 20).float().mean():.0%}; speed "
    f"{(after_vel[ok].norm(dim=-1) / speed[ok]).median():.2f}x commanded"
  )
  env.close()


if __name__ == "__main__":
  main()
