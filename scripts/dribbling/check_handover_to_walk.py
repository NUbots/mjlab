"""Hand-over: a ball skill, then the walk.

Runs a ball-skill policy in its own play environment and, at the moment a game
controller would hand back to walking, switches each robot to the external walk
policy with a fresh twist command, then walks for ``WALK_S`` seconds. The walk's
"last action" input is set from the joints' current positions at the switch,
which is what the robot's controller should do too.

Hand-over moments, per skill (each with a random extra 0-0.6 s):
  dribble: 2-4 s into dribbling; kick / air shot: after the strike;
  receive: once the ball is settled; first touch / first-time pass: after the
  touch has redirected the ball.

Walk commands after the switch, a quarter each: stand still; walk forward
0.3-0.6 m/s; walk forward 0.4 m/s while turning +-0.5 rad/s; turn on the spot.

Run with:
  uv run python scripts/dribbling/check_handover_to_walk.py <task> <ckpt.pt>
"""

import sys
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

sys.path.insert(0, str(Path(__file__).parent))
from demo_walk_receive import WALK_ONNX, Gains  # noqa: E402
from walk_onnx import WalkPolicy  # noqa: E402

NUM_ENVS = 1024
WALK_S = 4.0
MAX_SKILL_S = 10.0
COMMANDS = ("stand", "forward", "forward+turn", "turn on the spot")


def _event(task: str, term) -> torch.Tensor:
  if "Dribble" in task:
    return torch.ones_like(term.vel_command_w[:, 0], dtype=torch.bool)
  if "Kick" in task:
    return term.struck
  if "Receive" in task:
    return term.settled
  return term.after_redirect


def main() -> None:
  task, ckpt = sys.argv[1], sys.argv[2]
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = NUM_ENVS
  cfg.curriculum = {}
  cfg.episode_length_s = 30.0
  cfg.events.pop("push_robot", None)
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
  term = base.command_manager.get_term("ball_velocity")
  robot = base.scene["robot"]
  n, dev, dt = base.num_envs, base.device, base.step_dt

  kind = torch.arange(n, device=dev) % 4
  twist = torch.zeros(n, 3, device=dev)
  twist[kind == 1, 0] = torch.empty(int((kind == 1).sum()), device=dev).uniform_(
    0.3, 0.6
  )
  twist[kind == 2, 0] = 0.4
  sign = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
  twist[kind == 2, 2] = 0.5 * sign[kind == 2]
  twist[kind == 3, 2] = 0.8 * sign[kind == 3]

  extra = (torch.rand(n, device=dev) * 0.6 / dt).long()
  if "Dribble" in task:
    extra += int(2.0 / dt) + (torch.rand(n, device=dev) * 2.0 / dt).long()
  since = torch.full((n,), -1, dtype=torch.long, device=dev)
  walking = torch.zeros(n, dtype=torch.bool, device=dev)
  walked = torch.zeros(n, dtype=torch.long, device=dev)
  ended = torch.zeros(n, dtype=torch.bool, device=dev)  # Reset before finishing.
  fell = torch.zeros(n, dtype=torch.bool, device=dev)
  walk_steps = int(WALK_S / dt)
  obs, _ = env.reset()
  gains.use(walk=False)
  with torch.no_grad():
    for _ in range(int((MAX_SKILL_S + WALK_S) / dt)):
      since = torch.where((since < 0) & _event(task, term), 0, since)
      switch = ~walking & ~ended & (since >= 0) & (since >= extra)
      if switch.any():
        walking |= switch
        joint = robot.data.joint_pos
        walk.last_action[switch] = ((joint - walk.default) / walk.scale)[switch]
      # Gains are the same for the walk and the skills on the real-gain set; the
      # switch is kept so an older skill still gets its own gains.
      action = torch.where(walking[:, None], walk(twist), skill(obs))
      obs, _, dones, _ = env.step(action)
      done = dones.bool()
      up = robot.data.projected_gravity_b[:, 2] < -0.5
      live = walking & ~ended & (walked < walk_steps)
      fell |= live & (done | ~up)
      walked += live.long()
      ended |= done & ~(walking & (walked >= walk_steps))
      since = torch.where(since >= 0, since + 1, since)
      if (walked >= walk_steps).logical_or(ended).all():
        break

  tried = walking
  ok = tried & ~fell & (walked >= walk_steps)
  print(f"RESULT {task} -> walk ({ckpt})")
  print(
    f"RESULT switched {tried.float().mean():.0%} of {n}; fell within {WALK_S:.0f} s "
    f"of walking: {(fell & tried).float().sum() / tried.float().sum():.1%}; walked "
    f"the full {WALK_S:.0f} s {ok.float().sum() / tried.float().sum():.0%}"
  )
  for k, name in enumerate(COMMANDS):
    sel = tried & (kind == k)
    print(
      f"RESULT   {name:17s}: n={int(sel.sum())}, fell "
      f"{(fell & sel).float().sum() / sel.float().sum().clamp(min=1):.1%}"
    )
  env.close()


if __name__ == "__main__":
  main()
