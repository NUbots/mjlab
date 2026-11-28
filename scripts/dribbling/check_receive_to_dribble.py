"""Hand over from the receive policy to the dribble policy, untrained.

Runs the receive policy on a pass, then at a fixed time switches control to
the dribble policy with a fresh ball-velocity command, and reports whether
the dribble gets going: falls, ball kept, ball speed along the command.

Run with:
  uv run python scripts/dribbling/check_receive_to_dribble.py <receive.pt> <dribble.pt>
"""

import math
import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp import ReceiveCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Receive-Flat-Booster-K1"
SWITCH_STEP = 200  # 4 s: the pass has arrived and been held.
DRIBBLE_STEPS = 400  # 8 s of dribbling after the switch.
COMMAND_SPEED = 1.0


def main() -> None:
  device = "cuda:0"
  env_cfg = load_env_cfg(TASK, play=True)
  env_cfg.scene.num_envs = 1024
  env_cfg.curriculum = {}
  env_cfg.episode_length_s = 30.0
  agent_cfg = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  policies = []
  for ckpt in sys.argv[1:3]:
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=device)
    policies.append(runner.get_inference_policy(device=device))
  receive, dribble = policies

  robot, ball = base.scene["robot"], base.scene["ball"]
  rx = base.command_manager.get_term("ball_velocity")
  assert isinstance(rx, ReceiveCommand)
  n = base.num_envs
  obs, _ = env.reset()
  alive = torch.ones(n, dtype=torch.bool, device=device)
  with torch.no_grad():
    for _ in range(SWITCH_STEP):
      obs, _, dones, _ = env.step(receive(obs))
      alive &= ~dones.bool()
  trapped = alive & rx.settled
  print(
    f"Before the switch: stayed up {alive.float().mean():.0%}, trapped and held "
    f"{trapped.float().sum() / alive.float().sum():.0%}"
  )

  # A dribble command in a random direction relative to the robot's heading.
  angle = robot.data.heading_w + torch.empty(n, device=device).uniform_(
    -math.pi, math.pi
  )
  command = COMMAND_SPEED * torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)
  kept = trapped.clone()
  along_sum = torch.zeros(n, device=device)
  along_late = torch.zeros(n, device=device)
  with torch.no_grad():
    for step in range(DRIBBLE_STEPS):
      rx.vel_command_w[:, :2] = command
      obs, _, dones, _ = env.step(dribble(obs))
      alive &= ~dones.bool()
      rel = ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]
      kept &= alive & (rel.norm(dim=-1) < 1.0)
      along = (ball.data.root_link_lin_vel_w[:, :2] * command).sum(dim=-1)
      along_sum += along / COMMAND_SPEED / DRIBBLE_STEPS
      if step >= DRIBBLE_STEPS // 2:
        along_late += along / COMMAND_SPEED / (DRIBBLE_STEPS // 2)
  started = trapped
  fell = started & ~alive
  print(
    f"After the switch ({int(started.sum())} robots that had trapped the ball, "
    f"dribble command {COMMAND_SPEED} m/s in a random direction, "
    f"{DRIBBLE_STEPS * 0.02:.0f} s):"
  )
  print(
    f"  fell {fell.float().sum() / started.float().sum():.0%}; kept the ball "
    f"within 1 m throughout {kept.float().sum() / started.float().sum():.0%}"
  )
  print(
    f"  ball speed along the command: {along_sum[kept].mean():.2f} m/s over the "
    f"whole 8 s, {along_late[kept].mean():.2f} m/s over the last 4 s"
  )
  env.close()


if __name__ == "__main__":
  main()
