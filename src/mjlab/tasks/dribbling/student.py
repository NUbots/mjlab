"""One student policy distilled from the K1 ball-skill experts (after MESSI, 2026).

Every ball skill shares one 234-number observation and one 22-joint action
layout with the same defaults, scales and gains (see
``policies/CONTROLLER_INTERFACE.md``), so the student takes that observation
plus a one-hot naming the skill, and is trained with DAgger to reproduce each
expert's mean action on the states the student itself visits
(``scripts/dribbling/train_student.py``).

The student does not choose the skill: whatever drives it (a person, a
behaviour layer) sets the skill one-hot and the skill's command, as it would
pick which expert to run.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from rsl_rl.modules.normalization import EmpiricalNormalization
from torch import nn


@dataclass(frozen=True)
class Skill:
  name: str
  task_id: str
  checkpoint: str


# The real-robot-gains set of policies/BENCHMARKS.md, in one-hot order. The
# order is part of the student's interface: append, never reorder.
SKILLS: tuple[Skill, ...] = (
  Skill(
    "receive",
    "Mjlab-ReceiveWalk-Flat-Booster-K1",
    "policies/k1_receive_walk_v5_stable/model_19500.pt",
  ),
  Skill(
    "dribble",
    "Mjlab-Dribble-Flat-Booster-K1",
    "policies/k1_dribble_v13b_arms_low/model_33700.pt",
  ),
  Skill(
    "kick",
    "Mjlab-KickPower-Flat-Booster-K1",
    "policies/k1_kick_v10_handover/model_40493.pt",
  ),
  Skill(
    "air_shot",
    "Mjlab-KickAir-Flat-Booster-K1",
    "policies/k1_kick_air_v6_handover/model_43292.pt",
  ),
  Skill(
    "first_touch",
    "Mjlab-FirstTouch-Flat-Booster-K1",
    "policies/k1_first_touch_v5_aim/model_26999.pt",
  ),
  Skill(
    "first_time_pass",
    "Mjlab-FirstTouchPass-Flat-Booster-K1",
    "policies/k1_first_touch_pass_v6_long_more/model_34290.pt",
  ),
)

# The flags each expert was last trained with (their run_*.sh scripts). The
# names do not overlap between skills, so one process can build every task as
# its expert saw it. They are read when ``mjlab.tasks`` is imported, so they
# must be in the environment before then.
EXPERT_ENV_FLAGS: dict[str, str] = {
  "MJLAB_K1_GAIN_RAMP_ITERS": "0",
  # Dribble v13b.
  "MJLAB_K1_DRIBBLE_CURVES": "1",
  "MJLAB_K1_DRIBBLE_TIGHT": "1",
  "MJLAB_K1_DRIBBLE_SPRINT": "1",
  "MJLAB_K1_DRIBBLE_ARMS_LOW": "-0.1,0.5",
  "MJLAB_K1_DRIBBLE_BANK": "policies/state_banks/k1_dribble_handover_bank_v3.pt",
  # Kick v10 and air shot v6.
  "MJLAB_K1_POWER_SPEED": "4.5,7.0",
  "MJLAB_K1_KICK_BANK": "policies/state_banks/k1_kick_handover_bank.pt",
  # Directional first touch v5.
  "MJLAB_K1_TOUCH_AIM": "1",
}

OBS_DIM = 234
NUM_ACTIONS = 22


class StudentPolicy(nn.Module):
  """MLP over the normalised shared observation and the skill one-hot."""

  def __init__(
    self,
    obs_dim: int = OBS_DIM,
    num_skills: int = len(SKILLS),
    num_actions: int = NUM_ACTIONS,
    hidden_dims: tuple[int, ...] = (1024, 512, 256),
  ) -> None:
    super().__init__()
    self.obs_dim = obs_dim
    self.num_skills = num_skills
    self.normalizer = EmpiricalNormalization(obs_dim)
    layers: list[nn.Module] = []
    width = obs_dim + num_skills
    for h in hidden_dims:
      layers += [nn.Linear(width, h), nn.ELU()]
      width = h
    layers.append(nn.Linear(width, num_actions))
    self.mlp = nn.Sequential(*layers)

  def forward(self, obs: torch.Tensor, skill_onehot: torch.Tensor) -> torch.Tensor:
    return self.mlp(torch.cat([self.normalizer(obs), skill_onehot], dim=-1))


class StudentOnnxWrapper(nn.Module):
  """One flat input for deployment: ``[obs (234), skill one-hot]``."""

  def __init__(self, student: StudentPolicy) -> None:
    super().__init__()
    self.student = student

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    obs_dim = self.student.obs_dim
    return self.student(x[..., :obs_dim], x[..., obs_dim:])


def load_student_policy(
  checkpoint: str, skill: str, device: str
) -> Callable[[Any], torch.Tensor]:
  """The student as one skill's policy: ``policy(obs) -> actions``, like an expert's.

  ``obs`` is the environment's observation dict; the student reads its ``actor``
  entry and appends ``skill``'s one-hot. Lets a check script written for an
  expert test the student unchanged.
  """
  ckpt = torch.load(checkpoint, map_location=device)
  names = [s["name"] for s in ckpt["skills"]]
  assert names == [s.name for s in SKILLS], f"skill order changed: {names}"
  student = StudentPolicy().to(device)
  student.load_state_dict(ckpt["student"])
  student.eval()
  onehot = torch.zeros(1, len(SKILLS), device=device)
  onehot[0, names.index(skill)] = 1.0

  def policy(obs: Any) -> torch.Tensor:
    actor = obs["actor"]
    return student(actor, onehot.expand(actor.shape[0], -1))

  return policy
