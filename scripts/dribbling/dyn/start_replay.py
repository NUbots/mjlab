"""Run a dribble policy in mjlab from NUSim's own figure-of-eight starts.

  uv run python scripts/dribbling/dyn/start_replay.py <policy.pt> <nubots log> [--copies 16]

The log must hold DYNREC lines (support::DynamicsRecorder) and BALLOBS lines
(skill::Walk at TRACE). Each figure-of-eight run is found where the dribble
command jumps from a hold to 0.6 m/s; mjlab is put in NUSim's recorded robot and
ball state there, warmed up over the three recorded steps before it, and the
policy then dribbles the upper 0.8 m circle under DribbleBench's pilot and
scoring (ball within 0.15 + R/2 of the line, within 1 m of the robot, 2 pi
swept). If mjlab fails from these starts too, the start is the problem; if it
succeeds, the difference is in the closed loop.
"""

import math
import sys
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, "scripts/dribbling/dyn")
import dynrec  # noqa: E402

import mjlab.tasks  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import (  # noqa: E402
  load_env_cfg,
  load_rl_cfg,
  load_runner_cls,
)

TASK = "Mjlab-Dribble-Flat-Booster-K1"
R, SPEED, WARM = 0.8, 0.6, 3


def run_starts(log: str) -> list[int]:
  """DYNREC indices where each run's dribble command starts. BALLOBS times are
  printed too coarsely to match, so the two are aligned by their order in the log."""
  out, quiet, n_dyn = [], 0, 0
  for line in open(log, errors="ignore"):
    if "DYNREC" in line:
      n_dyn += 1
      continue
    if "BALLOBS" not in line:
      continue
    v = [float(x) for x in line.split("BALLOBS")[1].split()[3:]]
    norm = math.hypot(v[220], v[221])
    if norm < 0.05:
      quiet += 1
    else:
      if quiet >= 10 and norm > 0.3:
        out.append(max(n_dyn - 1, 0))
      quiet = 0
  return out


def main() -> None:
  args = sys.argv[1:]
  copies = 16
  if "--copies" in args:
    i = args.index("--copies")
    copies = int(args[i + 1])
    del args[i : i + 2]
  ckpt, log = args
  d = dynrec.load([log])
  v_w, w_w = dynrec.root_velocity(d)
  idx = run_starts(log)
  starts = idx
  print(f"RESULT {len(starts)} runs found in the log")
  n = len(idx) * copies
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = n
  cfg.curriculum = {}
  cfg.episode_length_s = 3600.0
  cfg.terminations = {}
  cfg.events = {}
  cfg.commands["ball_velocity"].resampling_time_range = (1.0e6, 1.0e6)
  cfg.commands["ball_velocity"].rel_standing_envs = 0.0
  agent = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
  runner = load_runner_cls(TASK)(env, asdict(agent), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  dev = base.device
  robot, ball = base.scene["robot"], base.scene["ball"]
  term = base.action_manager.get_term("joint_pos")
  cmd = base.command_manager.get_term("ball_velocity")
  origin_env = base.scene.env_origins
  k0 = torch.tensor(np.repeat(idx, copies), device=dev)
  D = {
    k: torch.tensor(np.asarray(v), dtype=torch.float32, device=dev)
    for k, v in d.items()
  }
  D["v_w"] = torch.tensor(v_w, dtype=torch.float32, device=dev)
  D["w_w"] = torch.tensor(w_w, dtype=torch.float32, device=dev)

  def put(k: torch.Tensor) -> None:
    pos = D["pos"][k].clone()
    pos[:, :2] += origin_env[:, :2]
    robot.write_root_state_to_sim(
      torch.cat([pos, D["quat"][k], D["v_w"][k], D["w_w"][k]], 1)
    )
    robot.write_joint_state_to_sim(D["q"][k], D["dq"][k])
    bp = D["ball"][k].clone()
    bp[:, :2] += origin_env[:, :2]
    unit = torch.tensor([1.0, 0, 0, 0], device=dev).expand(n, 4)
    ball.write_root_link_pose_to_sim(torch.cat([bp, unit], 1))
    bv = torch.zeros(n, 6, device=dev)
    bv[:, :3] = D["ball_v"][k]
    ball.write_root_link_velocity_to_sim(bv)

  obs, _ = env.reset()
  with torch.no_grad():
    cmd.vel_command_w[:] = 0.0
    for w in range(WARM, 0, -1):
      put(k0 - w)
      obs, _, _, _ = env.step((D["q_cmd"][k0 - w] - term._offset) / term._scale)
    put(k0)
    # DribbleBench's frame: origin at the ball, x along the robot's heading
    q = D["quat"][k0]
    yaw = torch.atan2(
      2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)
    )
    o = D["ball"][k0][:, :2] + origin_env[:, :2]
    rec_gap = (D["ball"][k0][:, :2] - D["pos"][k0][:, :2]).norm(dim=1)
    print("DEBUG recorded ball-robot gap at the starts", rec_gap[::copies].tolist())
    c, s = torch.cos(yaw), torch.sin(yaw)
    centre = torch.tensor([0.0, R], device=dev)
    swept = torch.zeros(n, device=dev)
    prev = torch.full((n,), -math.pi / 2, device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    fail_t = torch.full((n,), float("nan"), device=dev)
    for step in range(int(20.0 / base.step_dt)):
      bw = ball.data.root_link_pos_w[:, :2] - o
      b = torch.stack([c * bw[:, 0] + s * bw[:, 1], -s * bw[:, 0] + c * bw[:, 1]], 1)
      rel = b - centre
      ang = torch.atan2(rel[:, 1], rel[:, 0])
      dlt = torch.atan2(torch.sin(ang - prev), torch.cos(ang - prev))
      swept += torch.where(alive & ~done, dlt, 0.0)
      prev = ang
      err = (rel.norm(dim=1) - R).abs()
      gap = (ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]).norm(
        dim=1
      )
      lost = alive & ~done & ((err > 0.15 + 0.5 * R) | (gap > 1.0))
      fail_t = torch.where(lost, step * base.step_dt, fail_t)
      alive &= ~lost
      done |= alive & (swept >= 2 * math.pi)
      ahead = ang + min(max(0.5 * R, 0.1), 0.5) / R
      tgt = centre + R * torch.stack([torch.cos(ahead), torch.sin(ahead)], 1)
      to = tgt - b
      to = SPEED * to / to.norm(dim=1, keepdim=True).clamp(min=1e-6)
      cmd.vel_command_w[:, 0] = c * to[:, 0] - s * to[:, 1]
      cmd.vel_command_w[:, 1] = s * to[:, 0] + c * to[:, 1]
      obs, _, _, _ = env.step(policy(obs))
  ok = done.view(len(idx), copies).float().mean(1)
  ft = fail_t.view(len(idx), copies)
  for i in range(len(idx)):
    print(
      f"RESULT run {i}: circle done in mjlab {ok[i]:.0%} of {copies} copies; "
      f"median time to failure {np.nanmedian(ft[i].cpu().numpy()) if torch.isnan(ft[i]).logical_not().any() else float('nan'):.1f} s"
    )
  print(
    f"RESULT overall: {done.float().mean():.0%} of circles done from NUSim's starts"
  )


if __name__ == "__main__":
  main()
