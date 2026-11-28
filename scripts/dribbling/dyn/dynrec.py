"""Read DYNREC lines (NUbots support::DynamicsRecorder) and cut them into replay
windows: the robot's state from NUSim's ground truth and joint feedback, and the
joint commands NUbots sent, at 50 Hz."""

import re

import numpy as np

J = 22


def load(paths: list[str]) -> dict[str, np.ndarray]:
  rows = []
  for p in paths:
    for line in open(p, errors="ignore"):
      if "DYNREC" not in line:
        continue
      vals = re.sub(r"\x1b\[[0-9;]*m", "", line).split("DYNREC")[1].split()
      if len(vals) == 3 + 2 * J + 3 + 3 * J + 7 + 6:
        rows.append([float(v) for v in vals])
  a = np.array(rows)
  o = 0
  out = {}
  for name, n in (
    ("t_cmd", 1),
    ("t_sens", 1),
    ("t_gt", 1),
    ("q", J),
    ("dq", J),
    ("gyro", 3),
    ("q_cmd", J),
    ("kp", J),
    ("kd", J),
    ("pos", 3),
    ("quat", 4),
    ("ball", 3),
    ("ball_v", 3),
  ):
    out[name] = a[:, o : o + n] if n > 1 else a[:, o]
    o += n
  return out


def _quat_mul(a, b):
  w1, x1, y1, z1 = a.T
  w2, x2, y2, z2 = b.T
  return np.stack(
    [
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ],
    1,
  )


def root_velocity(d: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
  """World-frame root linear and angular velocity by central differences."""
  t, p, q = d["t_gt"], d["pos"], d["quat"]
  v = np.zeros_like(p)
  w = np.zeros_like(p)
  dt = (t[2:] - t[:-2])[:, None]
  v[1:-1] = (p[2:] - p[:-2]) / dt
  conj = q[:-2] * np.array([1, -1, -1, -1])
  dq = _quat_mul(q[2:], conj)
  dq *= np.sign(dq[:, :1])
  w[1:-1] = 2.0 * dq[:, 1:] / dt
  return v, w


def windows(d: dict[str, np.ndarray], length: int, stride: int) -> np.ndarray:
  """Start indices of windows whose records are evenly spaced (~20 ms), with the
  robot upright and under a ball-skill or walk command throughout."""
  t = d["t_cmd"]
  gap = np.diff(t)
  ok_step = (gap > 0.012) & (gap < 0.028)
  upright = d["pos"][:, 2] > 0.45
  driven = d["kp"][:, 10:].min(1) > 1.0
  good = np.zeros(len(t), dtype=bool)
  good[1:-1] = ok_step[:-1] & ok_step[1:] & upright[1:-1] & driven[1:-1]
  starts = []
  k = 1
  while k + length + 1 < len(t):
    if good[k : k + length + 1].all():
      starts.append(k)
      k += stride
    else:
      k += 1
  return np.array(starts, dtype=int)
