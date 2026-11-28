"""Export a fitted actuator network checkpoint to TorchScript for training.

uv run python scripts/dribbling/dyn/export_uan.py <dir>/model_<n>.pt
"""

import os
import sys
from dataclasses import asdict

import torch
from tensordict import TensorDict

import mjlab.tasks  # noqa: F401
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_rl_cfg

OBS = 3 * (3 * 22 + 6)


class _ShapeEnv:
  """Only what the runner needs to build the networks."""

  num_envs, num_actions, max_episode_length = 1, 22, 25
  device = torch.device("cpu")
  episode_length_buf = torch.zeros(1, dtype=torch.long)
  cfg = None

  @property
  def unwrapped(self):
    return self

  def get_observations(self) -> TensorDict:
    return TensorDict({"uan": torch.zeros(1, OBS)}, batch_size=[1])


def main() -> None:
  ckpt = sys.argv[1]
  agent = asdict(load_rl_cfg("Mjlab-Dribble-Flat-Booster-K1"))
  agent["obs_groups"] = {"actor": ("uan",), "critic": ("uan",)}
  agent["algorithm"].pop("symmetry_cfg", None)
  agent["algorithm"]["class_name"] = "PPO"
  agent["clip_actions"] = None
  keys = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
  std_type = "log" if "distribution.log_std_param" in keys else "scalar"
  agent["actor"]["distribution_cfg"] = {
    "class_name": "GaussianDistribution",
    "init_std": 0.1,
    "std_type": std_type,
  }
  runner = MjlabOnPolicyRunner(_ShapeEnv(), agent, log_dir=None, device="cpu")
  runner.load(ckpt, map_location="cpu")
  out = os.path.dirname(ckpt)
  runner.export_policy_to_jit(out, "uan.pt")
  print("Exported", os.path.join(out, "uan.pt"))


if __name__ == "__main__":
  main()
