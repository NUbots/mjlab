"""Merge state banks into one, taking a fixed share of the states from each.

Run with:
  uv run python scripts/dribbling/merge_state_banks.py <out.pt> <bank.pt>:<share> ...

Shares are fractions of the merged bank's size, which is the first bank's size;
a bank with fewer states than its share is sampled with repeats.
"""

import sys

import torch

from mjlab.tasks.dribbling.mdp.events import STATE_BANK_KEYS


def main() -> None:
  out = sys.argv[1]
  specs = [arg.rsplit(":", 1) for arg in sys.argv[2:]]
  banks = [(torch.load(path), float(share)) for path, share in specs]
  total = len(banks[0][0]["joint_pos"])
  parts: dict[str, list[torch.Tensor]] = {}
  for (bank, share), (path, _) in zip(banks, specs, strict=True):
    size = len(bank["joint_pos"])
    count = int(round(share * total))
    rows = (
      torch.randperm(size)[:count] if count <= size else torch.randint(size, (count,))
    )
    for key in STATE_BANK_KEYS:
      if key in bank:
        parts.setdefault(key, []).append(bank[key][rows])
    print(f"{path}: {count} of {size} states")
  merged = {key: torch.cat(values) for key, values in parts.items()}
  torch.save({**merged, "sources": [path for path, _ in specs]}, out)
  print(f"Saved {len(merged['joint_pos'])} states to {out}")


if __name__ == "__main__":
  main()
