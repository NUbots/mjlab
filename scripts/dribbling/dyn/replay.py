"""Replay NUSim-recorded joint commands in mjlab from the recorded states and
measure how far mjlab's motion drifts from NUSim's.

  uv run python scripts/dribbling/dyn/replay.py <nubots log>... [--length 25]

Each window starts from a recorded state (NUSim's true torso pose and velocity,
the joint feedback, the ball), is warmed up over three recorded steps so the
actuator delay line holds real commands, then runs open loop on the recorded
commands. The mjlab configuration is whatever the environment variables give
(MJLAB_K1_SIM, MJLAB_K1_TORQUE_SPEED, MJLAB_K1_DELAY_LAG, ...)."""

import sys

import numpy as np
import torch

sys.path.insert(0, "scripts/dribbling/dyn")
import dynrec  # noqa: E402

import mjlab.tasks  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

TASK = "Mjlab-Dribble-Flat-Booster-K1"
WARM = 3
LEGS = slice(10, 22)
GROUPS = {
  "hip pitch": [10, 16],
  "hip roll": [11, 17],
  "hip yaw": [12, 18],
  "knee": [13, 19],
  "ankle pitch": [14, 20],
  "ankle roll": [15, 21],
  "arms": list(range(2, 10)),
  "head": [0, 1],
}


def make_env(n: int) -> ManagerBasedRlEnv:
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = n
  cfg.curriculum = {}
  cfg.episode_length_s = 3600.0
  cfg.terminations = {}
  # Nominal model: no randomized gains, encoder bias, CoM or friction.
  cfg.events = {}
  return ManagerBasedRlEnv(cfg=cfg, device="cuda:0")


def main() -> None:
  args = sys.argv[1:]
  length = 25
  if "--length" in args:
    i = args.index("--length")
    length = int(args[i + 1])
    del args[i : i + 2]
  d = dynrec.load(args)
  v_w, w_w = dynrec.root_velocity(d)
  starts = dynrec.windows(d, length + WARM, stride=10) + WARM
  starts = starts[:4096]
  n = len(starts)
  print(f"RESULT {len(d['t_cmd'])} records, {n} windows of {length} steps")
  env = make_env(n)
  dev = env.device
  robot, ball = env.scene["robot"], env.scene["ball"]
  term = env.action_manager.get_term("joint_pos")
  scale, offset = term._scale, term._offset
  T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)  # noqa: E731
  origin = env.scene.env_origins
  # NUbots' gains against mjlab's
  kp_rec = d["kp"][starts].mean(0)
  kp_sim = (
    robot.data.joint_stiffness[0].cpu().numpy()
    if hasattr(robot.data, "joint_stiffness")
    else None
  )
  print(
    "RESULT recorded leg kp",
    np.round(kp_rec[LEGS], 1),
    "kd",
    np.round(d["kd"][starts].mean(0)[LEGS], 2),
  )
  if kp_sim is not None:
    print("RESULT mjlab leg kp   ", np.round(kp_sim[LEGS], 1))

  def put_state(k: np.ndarray) -> None:
    pos = T(d["pos"][k])
    pos[:, :2] += origin[:, :2]
    root = torch.cat([pos, T(d["quat"][k]), T(v_w[k]), T(w_w[k])], 1)
    robot.write_root_state_to_sim(root)
    robot.write_joint_state_to_sim(T(d["q"][k]), T(d["dq"][k]))
    bp = T(d["ball"][k])
    bp[:, :2] += origin[:, :2]
    bpose = torch.cat([bp, T(np.tile([1.0, 0, 0, 0], (len(k), 1)))], 1)
    ball.write_root_link_pose_to_sim(bpose)
    bv = torch.zeros(len(k), 6, device=dev)
    bv[:, :3] = T(d["ball_v"][k])
    ball.write_root_link_velocity_to_sim(bv)

  def act(k: np.ndarray) -> torch.Tensor:
    return (T(d["q_cmd"][k]) - offset) / scale

  env.reset()
  with torch.no_grad():
    for w in range(WARM, 0, -1):
      put_state(starts - w)
      env.step(act(starts - w))
    put_state(starts)
    errs, z_err, tilt_err, xy_err = [], [], [], []
    for i in range(length):
      env.step(act(starts + i))
      k = starts + i + 1
      q = robot.data.joint_pos
      errs.append((q - T(d["q"][k])).cpu().numpy())
      p = robot.data.root_link_pos_w.clone()
      p[:, :2] -= origin[:, :2]
      z_err.append((p[:, 2] - T(d["pos"][k][:, 2])).cpu().numpy())
      xy_err.append(torch.norm(p[:, :2] - T(d["pos"][k][:, :2]), dim=1).cpu().numpy())
      qs = robot.data.root_link_quat_w
      qr = T(d["quat"][k])
      dot = (qs * qr).sum(1).abs().clamp(max=1.0)
      tilt_err.append(torch.rad2deg(2 * torch.acos(dot)).cpu().numpy())
  E = np.stack(errs)  # [length, n, 22]
  for h in (1, 5, 10, length):
    if h > length:
      continue
    e = E[h - 1]
    print(
      f"RESULT after {h:2d} steps ({h * 20:3d} ms): leg joint RMS error "
      f"{np.sqrt((e[:, LEGS] ** 2).mean()):.4f} rad, torso orientation error "
      f"{np.median(tilt_err[h - 1]):.2f} deg (median), height error "
      f"{np.median(np.abs(z_err[h - 1])) * 100:.1f} cm, xy drift "
      f"{np.median(xy_err[h - 1]) * 100:.1f} cm"
    )
  e10 = E[min(9, length - 1)]
  print(
    "RESULT by joint group after 10 steps (RMS rad):",
    ", ".join(f"{g} {np.sqrt((e10[:, j] ** 2).mean()):.3f}" for g, j in GROUPS.items()),
  )
  # Bias: does mjlab lag NUSim (error anti-correlated with recorded motion)?
  dq = d["q"][starts + 2] - d["q"][starts + 1]
  e2 = E[1]
  r = np.sum(e2[:, LEGS] * dq[:, LEGS]) / (np.sum(dq[:, LEGS] ** 2) + 1e-9)
  print(
    f"RESULT error along the recorded motion after 2 steps: {r:+.2f} of a step "
    "(negative: mjlab moves less or later than NUSim)"
  )


if __name__ == "__main__":
  main()
