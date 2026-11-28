"""Zero-shot check: run a ball-skill policy with another PD gain set.

Only kp / kd change; default pose, action scale and actuator delay stay as
trained, so the policy's output still means the same target angles. Reports
falls and the task's own command metrics over one episode on 512 robots.

Run with:
  uv run python scripts/dribbling/check_gain_swap.py <task> <ckpt.pt> [gains.onnx]

Without ``gains.onnx`` the configured gains are used (the baseline).
``LONG_PASS=1`` in the environment makes every pass in a receiving task 5-8 m
long, missing the robot by up to 6.4 deg.
"""

import math
import os
import sys
from dataclasses import asdict, replace

import onnx
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

GROUPS = {
  "Hip_Pitch": "Left_Hip_Pitch",
  "Hip_Roll": "Left_Hip_Roll",
  "Hip_Yaw": "Left_Hip_Yaw",
  "Knee": "Left_Knee_Pitch",
  "Ankle": "Left_Ankle_Pitch",
  "Shoulder": "Left_Shoulder_Pitch",
  "Head": "Head_Yaw",
}


def set_gains(cfg, onnx_path: str) -> None:
  meta = {p.key: p.value for p in onnx.load(onnx_path).metadata_props}
  names = meta["joint_names"].split(",")
  kp = dict(zip(names, map(float, meta["joint_stiffness"].split(",")), strict=True))
  kd = dict(zip(names, map(float, meta["joint_damping"].split(",")), strict=True))
  robot = cfg.scene.entities["robot"]
  acts = []
  for act in robot.articulation.actuators:
    key = next(
      k for k in GROUPS if any(k.lower() in e.lower() for e in act.target_names_expr)
    )
    j = GROUPS[key]
    acts.append(replace(act, stiffness=kp[j], damping=kd[j]))
  robot.articulation = replace(robot.articulation, actuators=tuple(acts))


def main() -> None:
  task, ckpt = sys.argv[1], sys.argv[2]
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = 512
  cfg.curriculum = {}
  if len(sys.argv) > 3:
    set_gains(cfg, sys.argv[3])
  if os.environ.get("LONG_PASS") == "1":
    params = cfg.events["launch_pass"].params
    params["distance_range"] = (5.0, 8.0)
    params["offset_angle"] = math.atan(0.45 / 4.0)
  if os.environ.get("PASS_RANGE"):  # "lo,hi" in m, e.g. 1.8,4.0.
    lo, hi = (float(x) for x in os.environ["PASS_RANGE"].split(","))
    params = cfg.events["launch_pass"].params
    params["distance_range"] = (lo, hi)
  agent = load_rl_cfg(task)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
  runner = load_runner_cls(task)(env, asdict(agent), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  cmd = next(iter(base.command_manager._terms.values()))
  n = base.num_envs
  done = torch.zeros(n, dtype=torch.bool, device=base.device)
  fell = torch.zeros(n, dtype=torch.bool, device=base.device)
  sums: dict[str, torch.Tensor] = {}
  counts = torch.zeros(n, device=base.device)
  obs, _ = env.reset()
  # Play configs can have very long episodes; 20 s is enough here.
  steps = min(int(cfg.episode_length_s / base.step_dt) - 2, 1000)
  with torch.no_grad():
    for _ in range(steps):
      obs, _, dones, extras = env.step(policy(obs))
      alive = ~done
      for k, v in cmd.metrics.items():
        sums.setdefault(k, torch.zeros(n, device=base.device))
        sums[k] += torch.where(alive, v, torch.zeros_like(v))
      counts += alive.float()
      term = base.termination_manager.terminated
      fell |= alive & term
      done |= dones.bool()
  label = sys.argv[3] if len(sys.argv) > 3 else "configured gains"
  if os.environ.get("LONG_PASS") == "1":
    label += ", passes 5-8 m"
  out = " ".join(
    f"{k}={(sums[k] / counts.clamp(min=1)).mean():.3f}" for k in sorted(sums)
  )
  print(f"RESULT {task} [{label}] fell={fell.float().mean():.0%} {out}")
  env.close()


if __name__ == "__main__":
  main()
