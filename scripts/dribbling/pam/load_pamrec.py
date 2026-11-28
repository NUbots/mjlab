"""Read PAMREC lines (NUbots support::PerceptionRecorder) from NUbots console logs."""

import re
import sys

import numpy as np

COLS = (
  "t lat n tx ty tz mx my mz ux uy uz rad gx gy gz hyv hpv hy hp "
  "grx gry grz bx by bz vx vy vz dt_motion lat2 tgx tgy tgz dt_truth"
).split()


def load(paths: list[str]) -> dict[str, np.ndarray]:
  rows = []
  for p in paths:
    for line in open(p, errors="ignore"):
      if "PAMREC" not in line:
        continue
      vals = re.sub(r"\x1b\[[0-9;]*m", "", line).split("PAMREC")[1].split()
      if len(vals) == len(COLS):
        rows.append([float(v) for v in vals])
  a = np.array(rows)
  return {c: a[:, i] for i, c in enumerate(COLS)}


if __name__ == "__main__":
  d = load(sys.argv[1:])
  print(len(d["t"]), "frames")
