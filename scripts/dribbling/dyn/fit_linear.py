"""Fit a per-joint linear correction of mjlab's joint targets to recorded motion.

  uv run python scripts/dribbling/dyn/fit_linear.py <out.json> <nubots log>... \
      [--gens 150] [--pop 64] [--windows 64]

The corrected target of joint j is

  q*_j + g_j (q*_j - q_j) + d_j 0.02 dq_j + h_j (q*_j(t) - q*_j(t-1)),

with q* the recorded command: g rescales the PD stiffness, d the damping and h
leads (or lags) the command. Left and right share their values (12 groups of
3). A diagonal evolution strategy scores every candidate on the same replay
windows (scripts/dribbling/dyn/fit_uan.py's ReplayEnv) by leg joint error,
arm joint error and torso orientation error, and the result is checked on the
held-out last 15% of the recording.
"""

import json
import sys

import numpy as np
import torch

sys.path.insert(0, "scripts/dribbling/dyn")
import dynrec  # noqa: E402
from fit_uan import LENGTH, WARM, ReplayEnv  # noqa: E402

# Joint groups in JointIndexK1 order (left and right share).
GROUPS = [
  [0],
  [1],
  [2, 6],
  [3, 7],
  [4, 8],
  [5, 9],
  [10, 16],
  [11, 17],
  [12, 18],
  [13, 19],
  [14, 20],
  [15, 21],
]
NAMES = [
  "head yaw",
  "head pitch",
  "shoulder pitch",
  "shoulder roll",
  "elbow pitch",
  "elbow yaw",
  "hip pitch",
  "hip roll",
  "hip yaw",
  "knee",
  "ankle pitch",
  "ankle roll",
]
NP = 3 * len(GROUPS)


def expand(theta: torch.Tensor) -> torch.Tensor:
  """[n, 3 * groups] -> [n, 3, 22] per-joint (g, d, h)."""
  n = theta.shape[0]
  t = theta.view(n, 3, len(GROUPS))
  out = torch.zeros(n, 3, 22, device=theta.device)
  for gi, js in enumerate(GROUPS):
    for j in js:
      out[:, :, j] = t[:, :, gi]
  return out


@torch.inference_mode()
def rollout(env: ReplayEnv, starts: torch.Tensor, per_env: torch.Tensor):
  """Replay windows ``starts`` (one per env) with per-env parameters [n, 3, 22].
  Returns per-env mean leg RMS, arm RMS and orientation error (deg)."""
  D = env.D
  for w in range(WARM, 0, -1):
    env._put_state(starts - w)
    env._apply(D["q_cmd"][starts - w])
  env._put_state(starts)
  g, dd, h = per_env[:, 0], per_env[:, 1], per_env[:, 2]
  r = env.robot.data
  leg = torch.zeros(len(starts), device=env.device)
  arm = torch.zeros_like(leg)
  ori = torch.zeros_like(leg)
  for t in range(LENGTH):
    k = starts + t
    cmd, prev = D["q_cmd"][k], D["q_cmd"][k - 1]
    target = cmd + g * (cmd - r.joint_pos) + dd * 0.02 * r.joint_vel + h * (cmd - prev)
    env._apply(target)
    e = r.joint_pos - D["q"][k + 1]
    leg += (e[:, 10:] ** 2).mean(1)
    arm += (e[:, :10] ** 2).mean(1)
    dot = (r.root_link_quat_w * D["quat"][k + 1]).sum(1).abs().clamp(max=1.0)
    ori += torch.rad2deg(2 * torch.acos(dot))
  return (leg / LENGTH).sqrt(), (arm / LENGTH).sqrt(), ori / LENGTH


def score(leg, arm, ori):
  return leg + 0.2 * arm + 0.004 * ori


def evaluate(env: ReplayEnv, windows: np.ndarray, theta: np.ndarray) -> dict:
  n = env.num_envs
  dev = env.device
  idx = np.resize(windows, n)
  per = expand(torch.tensor(theta, dtype=torch.float32, device=dev).expand(n, NP))
  leg, arm, ori = rollout(env, torch.tensor(idx, device=dev), per)
  return {
    "leg_rms": round(leg.mean().item(), 4),
    "arm_rms": round(arm.mean().item(), 4),
    "ori_deg": round(ori.mean().item(), 2),
  }


def main() -> None:
  args = sys.argv[1:]
  opts = {"--gens": 150, "--pop": 64, "--windows": 64}
  for key in list(opts):
    if key in args:
      i = args.index(key)
      opts[key] = int(args[i + 1])
      del args[i : i + 2]
  out, logs = args[0], args[1:]
  data = dynrec.load(logs)
  starts = dynrec.windows(data, LENGTH + WARM + 1, stride=5) + WARM
  cut = int(0.85 * len(data["t_cmd"]))
  train, held = starts[starts + LENGTH < cut], starts[starts > cut]
  pop, nw = opts["--pop"], opts["--windows"]
  env = ReplayEnv(data, train, pop * nw)
  dev = env.device
  rng = np.random.default_rng(0)
  mean = np.zeros(NP)
  sigma = np.full(NP, 0.3)
  mu = pop // 4
  w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
  w /= w.sum()
  zero = evaluate(env, train[rng.choice(len(train), nw)], mean)
  print(f"FIT start (no correction) on a training batch: {zero}", flush=True)
  for gen in range(opts["--gens"]):
    batch = train[rng.choice(len(train), nw, replace=False)]
    eps = rng.standard_normal((pop, NP))
    eps[0] = 0.0  # keep the current mean in the population
    cand = mean + sigma * eps
    theta = torch.tensor(np.repeat(cand, nw, axis=0), dtype=torch.float32, device=dev)
    st = torch.tensor(np.tile(batch, pop), device=dev)
    leg, arm, ori = rollout(env, st, expand(theta))
    s = score(leg, arm, ori).view(pop, nw).mean(1).cpu().numpy()
    order = np.argsort(s)
    sel = eps[order[:mu]]
    mean = mean + sigma * (w[:, None] * sel).sum(0)
    spread = np.sqrt((w[:, None] * sel**2).sum(0))
    sigma = sigma * np.exp(0.2 * (spread - 1.0))
    sigma = np.clip(sigma, 0.005, 1.0)
    if gen % 10 == 0 or gen == opts["--gens"] - 1:
      print(
        f"FIT gen {gen}: best {s[order[0]]:.4f}, current mean {s[0]:.4f}, "
        f"sigma mean {sigma.mean():.3f}",
        flush=True,
      )
  result = {
    "groups": NAMES,
    "g": mean[:12].tolist(),
    "d": mean[12:24].tolist(),
    "h": mean[24:].tolist(),
  }
  for name, win in (("training", train), ("held-out", held)):
    print(f"RESULT {name}: without the correction {evaluate(env, win, np.zeros(NP))}")
    print(f"RESULT {name}: with the correction    {evaluate(env, win, mean)}")
  for i, nm in enumerate(NAMES):
    print(
      f"RESULT {nm:15s} g {mean[i]:+.3f}  d {mean[12 + i]:+.3f}  h {mean[24 + i]:+.3f}"
    )
  with open(out, "w") as f:
    json.dump(result, f, indent=1)
  print("RESULT saved", out, "| kp scale = 1 + g, kd change = -kp d 0.02 / kd")


if __name__ == "__main__":
  main()
