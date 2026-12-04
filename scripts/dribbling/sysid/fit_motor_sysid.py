"""Check and fit a K1 motor sys-ID run (NUbots purpose::MotorSysId).

  uv run --with numba python scripts/dribbling/sysid/fit_motor_sysid.py <run dir> \
      [--joints l_knee,l_hip_pitch] [--out fit.json] [--check-only]

<run dir> is one recordings/motorsysid/<time>/ folder from the robot (meta.json,
state.f32, command.f32, segments.csv). Numba is optional; without it the fit is
about ten times slower.

First it checks the recording: sample rates, gaps, motor temperatures, and how
much the torso swung and turned on the rope. Then, for each joint tested, it
fits that joint's motor to its steps (both gain scales), chirp and ramp. The
joint is simulated alone while the rest of the robot, torso included, replays
its recorded motion:

  (I(t) + armature) ddq = clip(kp_s kp (q_cmd(t - delay) - q) - kd_s kd dq,
                               +-effort_limit) - c(t) - frictionloss tanh(dq / 0.02)

I(t) (the links' inertia about the joint) and c(t) (what gravity, the other
joints and the torso's motion push on this joint) come from mjlab's K1 model by
inverse dynamics along the recording. The torso's motion comes from the IMU:
its angular velocity and acceleration from the gyroscope, and gravity less the
torso's own acceleration from the accelerometer (which measures exactly that),
so a robot swinging and spinning on a rope is fine. On big steps the
neighbouring joints move 0.1 rad or more and the torso turns several degrees,
so holding either still instead would be far off. --fixed-torso ignores the
torso's motion (gravity from the mean accelerometer reading), for comparison.

kp and kd are the gains sent, so kp_s and kd_s are the motor's stiffness and
damping as a fraction of them; armature, frictionloss and delay compare
directly with mjlab's actuator config (k1_constants.py). Separately, Booster's
torque estimate (tau_est) is regressed on the same PD terms, which says whether
tau_est can stand in for the torque.

Checked on NUSim with a welded torso: ideal motors fit kp_s, kd_s 0.99-1.00,
armature within 4% of the model, no friction or delay; NUSim's motor model
(10-40 ms random delay) fits a 22-26 ms delay. Dangling from one rope by a
back handle (torso pitching 7-34 deg, 60 deg of spin): ideal motors fit kp_s and
kd_s 0.95-1.01 and armature within 1% (hip yaw 11%), where --fixed-torso gives
hip pitch kp_s 1.49, kd_s 1.69, armature 0; with the motor model the delay still
fits 21-26 ms. That model draws a new delay for every command, which a single
delay can't follow: the light joints' kp_s then drift (ankle pitch 1.14 welded).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import butter, filtfilt

from mjlab.asset_zoo.robots.booster_k1 import k1_constants as k1

# Optional: uv run --with numba (about ten times faster)
try:
  from numba import njit  # type: ignore
except ImportError:  # pragma: no cover

  def njit(f):
    return f


K1_XML = (
  Path(k1.__file__).parent / "xmls" / "k1.xml"
)  # joints in Booster JointIndexK1 order after the free joint

# Effort limit (N m) per joint, JointIndexK1 order (k1_constants.py)
_LEG = [
  k1.ACTUATOR_E6408.effort_limit,
  k1.ACTUATOR_E4315.effort_limit,
  k1.ACTUATOR_E4310.effort_limit,
  k1.ACTUATOR_E6416.effort_limit,
  k1.ACTUATOR_ANKLE.effort_limit,
  k1.ACTUATOR_ANKLE.effort_limit,
]
EFFORT = np.array(
  [k1.ACTUATOR_HT4438.effort_limit] * 2
  + [k1.ACTUATOR_R14.effort_limit] * 8
  + _LEG
  + _LEG
)
TESTS = ("steps", "chirp", "ramp")
DT = 0.001


def load_rows(path: Path, ncols: int) -> np.ndarray:
  a = np.fromfile(path, dtype="<f4")
  return a[: len(a) // ncols * ncols].reshape(-1, ncols).astype(np.float64)


def load_run(run: Path):
  meta = json.loads((run / "meta.json").read_text())
  state = load_rows(run / "state.f32", len(meta["state_columns"]))
  cmd = load_rows(run / "command.f32", len(meta["command_columns"]))
  with open(run / "segments.csv") as f:
    segments = list(csv.DictReader(f))
  return meta, state, cmd, segments


def state_fields(state: np.ndarray) -> dict[str, np.ndarray]:
  return {
    "t": state[:, 0],
    "q": state[:, 1:23],
    "dq": state[:, 23:45],
    "tau": state[:, 45:67],
    "temp": state[:, 67:89],
    "acc": state[:, 89:92],
    "gyro": state[:, 92:95],
    "rpy": state[:, 95:98],
  }


def cmd_fields(cmd: np.ndarray) -> dict[str, np.ndarray]:
  return {
    "t": cmd[:, 0],
    "seg": cmd[:, 1],
    "q": cmd[:, 2:24],
    "kp": cmd[:, 24:46],
    "kd": cmd[:, 46:68],
  }


def check(meta, s, c, segments) -> None:
  names = meta["joint_names"]
  t = s["t"]
  dts = np.diff(t)
  dtc = np.diff(c["t"])
  print(f"run: {meta.get('ended')}, host {meta.get('hostname')}, ", end="")
  print(f"{t[-1] - t[0]:.0f} s recorded, {meta.get('run_time', 0):.0f} s of plan")
  print(
    f"joint state: {len(t)} samples, median {1 / np.median(dts):.0f} Hz, "
    f"gaps > 10 ms: {(dts > 0.01).sum()} (longest {dts.max() * 1e3:.0f} ms)"
  )
  print(
    f"commands: {len(c['t'])}, median {1 / np.median(dtc):.0f} Hz, "
    f"gaps > 40 ms: {(dtc > 0.04).sum()} (longest {dtc.max() * 1e3:.0f} ms)"
  )
  pauses = [r for r in segments if r["name"] == "pause"]
  for r in pauses:
    print(f"  paused at {float(r['t_start']):.1f} s: {r['params']}")
  temp = s["temp"].max(axis=0)
  hot = np.argsort(temp)[::-1][:3]
  print(
    "hottest motors: "
    + ", ".join(f"{names[j]} {temp[j]:.0f} C" for j in hot)
    + f" (start {s['temp'][0].max():.0f} C)"
  )
  rp = np.degrees(s["rpy"])
  spin = np.degrees(np.unwrap(s["rpy"][:, 2]))
  print(
    f"torso: roll {rp[:, 0].min():.1f} to {rp[:, 0].max():.1f} deg,"
    f" pitch {rp[:, 1].min():.1f} to {rp[:, 1].max():.1f} deg, heading"
    f" {spin.min():.0f} to {spin.max():.0f} deg, gyro p99"
    f" {np.percentile(np.linalg.norm(s['gyro'], axis=1), 99):.2f} rad/s"
  )
  agree = imu_agreement(t, s["acc"], s["gyro"])
  if agree is not None:
    print(
      f"gyroscope vs accelerometer: r = {agree:.2f} (how well the gyro explains"
      " the turning of the measured gravity; near 1 = axes agree)"
    )
    if agree < 0.5:
      print("WARNING: the gyroscope's axes may not match the accelerometer's")
  if np.abs(s["tau"]).max() == 0:
    print("WARNING: tau_est is all zero: the torque estimate was not recorded")


def imu_agreement(t, acc, gyro) -> float | None:
  """Correlation of the measured gravity's turning with the gyroscope's.

  In the torso frame a vector fixed in the world turns as dv/dt = -w x v, and
  slowly the accelerometer reads mostly gravity. None if the torso hardly
  turned.
  """
  if len(t) < 500:
    return None
  f = lowpass(t, acc, 2.0)
  w = lowpass(t, gyro, 2.0)
  measured = np.gradient(f, t, axis=0)
  predicted = -np.cross(w, f)
  if np.percentile(np.linalg.norm(predicted, axis=1), 90) < 0.05:
    return None
  return float(np.corrcoef(measured.ravel(), predicted.ravel())[0, 1])


def floating_model() -> mujoco.MjModel:
  """mjlab's K1, rigid bodies only: no joint damping, springs or constraints."""
  model = mujoco.MjModel.from_xml_path(str(K1_XML))
  model.dof_damping[:] = 0.0
  model.jnt_stiffness[:] = 0.0
  model.dof_frictionloss[:] = 0.0
  model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
  return model


EPS = 1e-4


def coupling(model, data, j, q, dq, ddq, w, dw, f):
  """What the rest of the robot does to joint j, from the recorded motion.

  For each sample, with the torso at the origin and the world frame on it: the
  torque joint j needs with its own acceleration zero (gravity less the torso's
  acceleration, which is minus the accelerometer reading f; the torso's angular
  velocity w and acceleration dw; the other joints' accelerations through the
  mass matrix; Coriolis), its derivative in joint j's angle, and the links'
  inertia about joint j (without its rotor armature).
  """
  n = len(q)
  c, k, m = np.empty(n), np.empty(n), np.empty(n)
  dof = 6 + j
  unit = np.zeros(model.nv)
  unit[dof] = 1.0
  column = np.zeros(model.nv)
  data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
  data.qvel[:3] = 0.0
  data.qacc[:3] = 0.0
  for i in range(n):
    model.opt.gravity[:] = -f[i]
    data.qpos[7:] = q[i]
    data.qvel[3:6] = w[i]
    data.qvel[6:] = dq[i]
    data.qacc[3:6] = dw[i]
    data.qacc[6:] = ddq[i]
    data.qacc[dof] = 0.0
    mujoco.mj_inverse(model, data)
    c[i] = data.qfrc_inverse[dof]
    mujoco.mj_mulM(model, data, column, unit)
    m[i] = column[dof] - model.dof_armature[dof]
    data.qpos[7 + j] += EPS
    mujoco.mj_inverse(model, data)
    k[i] = (data.qfrc_inverse[dof] - c[i]) / EPS
  return c, k, m


def lowpass(t, x, cutoff_hz=15.0):
  """Zero-phase low-pass along time."""
  dt = float(np.median(np.diff(t)))
  b, a = butter(2, min(0.99, cutoff_hz * 2 * dt), output="ba")  # type: ignore[misc]
  return filtfilt(b, a, x, axis=0)


def acceleration(t, dq, cutoff_hz=15.0):
  """Accelerations from recorded velocities, low-passed (zero phase)."""
  return np.gradient(lowpass(t, dq, cutoff_hz), t, axis=0)


@njit
def simulate(
  t_out,
  c_out,
  k_out,
  m_out,
  q_meas,
  t_cmd,
  q_cmd,
  kp,
  kd,
  q0,
  dq0,
  effort,
  kp_s,
  kd_s,
  armature,
  friction,
  delay,
):
  """Joint j alone under PD, the rest of the robot replayed; q at each t_out."""
  n_out = len(t_out)
  n_cmd = len(t_cmd)
  out = np.empty(n_out)
  q = q0
  dq = dq0
  t = t_out[0]
  k = 0
  out[0] = q
  for i in range(1, n_out):
    cc = c_out[i - 1]
    kk = k_out[i - 1]
    mm = m_out[i - 1] + armature
    qm = q_meas[i - 1]
    while t < t_out[i] - 1e-9:
      h = min(DT, t_out[i] - t)
      tc = t - delay
      while k + 1 < n_cmd and t_cmd[k + 1] <= tc:
        k += 1
      target = q_cmd[k]
      # A command that lands inside this step counts for the part of it after
      if k + 1 < n_cmd and t_cmd[k + 1] < tc + h:
        f = (t_cmd[k + 1] - tc) / h
        target = f * q_cmd[k] + (1.0 - f) * q_cmd[k + 1]
      u = kp_s * kp[k] * (target - q) - kd_s * kd[k] * dq
      if u > effort:
        u = effort
      elif u < -effort:
        u = -effort
      # c was worked out where the recorded joint was: correct it to where the
      # simulated one is (mostly gravity's change with the angle)
      acc = (u - cc - kk * (q - qm) - friction * np.tanh(dq / 0.02)) / mm
      dq += acc * h
      q += dq * h
      t += h
    out[i] = q
  return out


def fit_joint(j, name, s, c, segments, model, args):
  rows = [
    r for r in segments if r["joint_name"] == name and r["name"] in TESTS and r["t_end"]
  ]
  if not rows:
    return None
  sel = np.zeros(len(s["t"]), bool)
  for r in rows:
    sel |= (s["t"] >= float(r["t_start"])) & (s["t"] < float(r["t_end"]))
  data = mujoco.MjData(model)
  arm0 = float(model.dof_armature[6 + j])
  mean_acc = s["acc"][sel].mean(axis=0)

  pieces = []
  for r in rows:
    t0, t1 = float(r["t_start"]), float(r["t_end"])
    si = np.nonzero((s["t"] >= t0) & (s["t"] < t1))[0]
    ci = np.nonzero((c["t"] >= t0 - 0.2) & (c["t"] < t1))[0]
    if len(si) < 50 or len(ci) < 5:
      continue
    ts = s["t"][si]
    ddq = acceleration(ts, s["dq"][si])
    if args.fixed_torso:
      w = np.zeros((len(si), 3))
      dw = np.zeros((len(si), 3))
      f = np.tile(mean_acc, (len(si), 1))
    else:
      w = lowpass(ts, s["gyro"][si])
      dw = acceleration(ts, s["gyro"][si])
      f = lowpass(ts, s["acc"][si])
    cc, kk, mm = coupling(model, data, j, s["q"][si], s["dq"][si], ddq, w, dw, f)
    gain = "" if float(r["gain_scale"]) == 1.0 else f" x{float(r['gain_scale']):g}"
    pieces.append(
      {
        "name": r["name"] + gain,
        "t": ts,
        "q": s["q"][si, j],
        "dq": s["dq"][si, j],
        "tau": s["tau"][si, j],
        "c": cc,
        "k": kk,
        "m": mm,
        "tc": c["t"][ci],
        "qc": c["q"][ci, j],
        "kp": c["kp"][ci, j],
        "kd": c["kd"][ci, j],
      }
    )
  inertia = float(np.median(np.concatenate([p["m"] for p in pieces])))

  def run(theta, p):
    return simulate(
      p["t"],
      p["c"],
      p["k"],
      p["m"],
      p["q"],
      p["tc"],
      p["qc"],
      p["kp"],
      p["kd"],
      p["q"][0],
      p["dq"][0],
      EFFORT[j],
      *theta,
    )

  def residuals(theta):
    return np.concatenate(
      [(run(theta, p) - p["q"]) / np.sqrt(len(p["t"])) for p in pieces]
    )

  bounds = ([0.1, 0.1, 0.0, 0.0, 0.0], [3.0, 5.0, max(0.5, 5 * arm0), 5.0, 0.1])
  best = None
  for d0 in args.delays:
    x0 = [1.0, 1.0, arm0, 0.02, d0]
    sol = least_squares(
      residuals,
      x0,
      bounds=bounds,
      x_scale=[1.0, 1.0, arm0 + 1e-3, 0.1, 0.01],
      diff_step=1e-3,
    )
    if best is None or sol.cost < best.cost:
      best = sol
  assert best is not None
  theta = best.x
  nominal = np.array([1.0, 1.0, arm0, 0.0, 0.0])
  per = {}
  for p in pieces:
    per[p["name"]] = {
      "rms_fit": float(np.sqrt(np.mean((run(theta, p) - p["q"]) ** 2))),
      "rms_nominal": float(np.sqrt(np.mean((run(nominal, p) - p["q"]) ** 2))),
    }

  # tau_est against the PD torque with the fitted delay
  tau_fit = None
  if np.abs(np.concatenate([p["tau"] for p in pieces])).max() > 0:
    a_rows, b = [], []
    for p in pieces:
      k = np.clip(
        np.searchsorted(p["tc"], p["t"] - theta[4], side="right") - 1, 0, None
      )
      pd_p = p["kp"][k] * (p["qc"][k] - p["q"])
      pd_d = -p["kd"][k] * p["dq"]
      a_rows.append(np.stack([pd_p, pd_d, np.ones_like(pd_p)], 1))
      b.append(p["tau"])
    a_mat, b_vec = np.concatenate(a_rows), np.concatenate(b)
    coef, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    r2 = 1 - np.var(b_vec - a_mat @ coef) / max(np.var(b_vec), 1e-12)
    tau_fit = {"kp_s": float(coef[0]), "kd_s": float(coef[1]), "r2": float(r2)}

  return {
    "kp_s": float(theta[0]),
    "kd_s": float(theta[1]),
    "armature": float(theta[2]),
    "armature_model": arm0,
    "link_inertia": inertia,
    "frictionloss": float(theta[3]),
    "delay": float(theta[4]),
    "segments": per,
    "tau_est": tau_fit,
  }


def main() -> None:
  ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
  ap.add_argument("run", type=Path)
  ap.add_argument("--joints", default="", help="comma-separated (default: all tested)")
  ap.add_argument(
    "--out", type=Path, default=None, help="JSON (default <run>/fit.json)"
  )
  ap.add_argument("--check-only", action="store_true")
  ap.add_argument(
    "--fixed-torso",
    action="store_true",
    help="ignore the torso's motion (gravity from the mean accelerometer)",
  )
  ap.add_argument(
    "--delays",
    type=lambda x: [float(v) for v in x.split(",")],
    default=[0.005, 0.03],
    help="starting delays (s) to fit from; the best fit wins",
  )
  args = ap.parse_args()

  meta, state, cmd, segments = load_run(args.run)
  s, c = state_fields(state), cmd_fields(cmd)
  check(meta, s, c, segments)
  if args.check_only:
    return

  names = meta["joint_names"]
  wanted = args.joints.split(",") if args.joints else meta["joints"]
  model = floating_model()
  results = {}
  print(
    f"\n{'joint':<17}{'kp_s':>6}{'kd_s':>6}{'armature':>10}{'(model)':>9}"
    f"{'friction':>9}{'delay ms':>9}  rms fit/nominal (mrad) per test"
    f"{'':>4}tau_est kp_s kd_s R2"
  )
  for name in wanted:
    if name not in names:
      sys.exit(f"unknown joint {name}")
    j = names.index(name)
    r = fit_joint(j, name, s, c, segments, model, args)
    if r is None:
      print(f"{name:<17} not tested in this run")
      continue
    results[name] = r
    per = " ".join(
      f"{k} {v['rms_fit'] * 1e3:.1f}/{v['rms_nominal'] * 1e3:.1f}"
      for k, v in r["segments"].items()
    )
    te = r["tau_est"]
    tau_txt = f"{te['kp_s']:.2f} {te['kd_s']:.2f} {te['r2']:.2f}" if te else "-"
    print(
      f"{name:<17}{r['kp_s']:6.2f}{r['kd_s']:6.2f}{r['armature']:10.4f}"
      f"{r['armature_model']:9.4f}{r['frictionloss']:9.3f}{r['delay'] * 1e3:9.1f}"
      f"  {per}    {tau_txt}"
    )
  out = args.out or args.run / "fit.json"
  out.write_text(json.dumps(results, indent=2))
  print(f"\nwrote {out}")


if __name__ == "__main__":
  main()
