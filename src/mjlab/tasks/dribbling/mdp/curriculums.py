"""Dribbling task curricula."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict, cast

import torch

from mjlab.tasks.dribbling.mdp.ball_command import BallVelocityCommandCfg
from mjlab.tasks.dribbling.mdp.receive_command import ReceiveCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class _BallCommandStageOptional(TypedDict, total=False):
  speed_range: tuple[float, float]
  resampling_time_range: tuple[float, float]
  initial_heading_range: tuple[float, float]


class BallCommandStage(_BallCommandStageOptional):
  step: int


def ball_command_stages(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  stages: list[BallCommandStage],
) -> dict[str, torch.Tensor]:
  """Step the ball command's speed range and turn frequency over training.

  JOGA Table VII: dribbling first learns with infrequent turns (a new command
  every 7 s), then the resampling interval is shortened and widened.
  """
  del env_ids  # Unused.
  term = env.command_manager.get_term(command_name)
  assert term is not None
  cfg = cast(BallVelocityCommandCfg, term.cfg)
  for stage in stages:
    if env.common_step_counter >= stage["step"]:
      if "speed_range" in stage:
        cfg.speed_range = stage["speed_range"]
      if "resampling_time_range" in stage:
        cfg.resampling_time_range = stage["resampling_time_range"]
      if "initial_heading_range" in stage:
        cfg.initial_heading_range = stage["initial_heading_range"]
  return {
    "speed_max": torch.tensor(cfg.speed_range[1]),
    "resample_min_s": torch.tensor(cfg.resampling_time_range[0]),
    "resample_max_s": torch.tensor(cfg.resampling_time_range[1]),
    "first_heading_max_deg": torch.tensor(math.degrees(cfg.initial_heading_range[1])),
  }


class _ReceiveStageOptional(TypedDict, total=False):
  distance_range: tuple[float, float]
  bearing_range: tuple[float, float]
  offset_range: tuple[float, float]
  arrival_speed_range: tuple[float, float]
  offset_angle: float
  settle_time: float
  side_threshold: float


class ReceiveStage(_ReceiveStageOptional):
  step: int


_PASS_KEYS = (
  "distance_range",
  "bearing_range",
  "offset_range",
  "arrival_speed_range",
  "offset_angle",
)


def receive_stages(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  event_name: str,
  stages: list[ReceiveStage],
) -> dict[str, torch.Tensor]:
  """Harder passes, a longer hold and a stricter side-of-foot test over time.

  JOGA Table VII, receiving.
  """
  del env_ids  # Unused.
  term = env.command_manager.get_term(command_name)
  assert term is not None
  cfg = cast(ReceiveCommandCfg, term.cfg)
  params = env.event_manager.get_term_cfg(event_name).params
  for stage in stages:
    if env.common_step_counter >= stage["step"]:
      for key in _PASS_KEYS:
        if key in stage:
          params[key] = stage[key]
      if "settle_time" in stage:
        cfg.settle_time = stage["settle_time"]
      if "side_threshold" in stage:
        cfg.side_threshold = stage["side_threshold"]
  return {
    "arrival_speed_max": torch.tensor(params["arrival_speed_range"][1]),
    "distance_max": torch.tensor(params["distance_range"][1]),
    "settle_time": torch.tensor(cfg.settle_time),
    "side_threshold": torch.tensor(cfg.side_threshold),
  }


@dataclass
class _GainRampState:
  start: int
  last: int
  acts: list[tuple[Any, tuple[float, float], torch.Tensor, torch.Tensor]]


# Ramp state per environment instance (one per training process in practice).
_GAIN_RAMP: dict[int, _GainRampState] = {}
# Steps between two calls above which the counter is taken to have been reset
# or restored (calls normally come every few steps, at each reset).
_COUNTER_JUMP = 50_000


def pd_gain_ramp(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  start_ratios: dict[str, tuple[float, float]],
  ramp_steps: int,
  asset_name: str = "robot",
) -> dict[str, torch.Tensor]:
  """Move PD gains from a start set to the configured set over ``ramp_steps``.

  For fine-tuning a policy trained on other gains: the configured gains are the
  target, and ``start_ratios`` gives start / target (kp, kd) per actuator group
  (a substring of the actuator's joint expressions). The ramp is counted from
  this term's first call, not from step zero, because a resumed run restores
  the step counter of the checkpoint after the first reset. Gains change only for environments being
  reset, and keep each robot's own randomisation of the configured gains.
  """
  asset = env.scene[asset_name]
  state = _GAIN_RAMP.get(id(env))
  if state is None:
    acts = []
    for act in asset.actuators:
      exprs = act.cfg.target_names_expr
      group = next(
        k for k in start_ratios if any(k.lower() in e.lower() for e in exprs)
      )
      # Per-robot randomisation already applied at startup, as a ratio.
      kp_dr = (act.stiffness / act.default_stiffness).clone()
      kd_dr = (act.damping / act.default_damping).clone()
      acts.append((act, start_ratios[group], kp_dr, kd_dr))
    counter = env.common_step_counter
    state = _GainRampState(start=counter, last=counter, acts=acts)
    _GAIN_RAMP[id(env)] = state
    env_ids = torch.arange(env.num_envs, device=env.device)
  # Resuming restores the checkpoint's step counter after the first reset;
  # a jump that large starts the ramp's clock again.
  if abs(env.common_step_counter - state.last) > _COUNTER_JUMP:
    state.start = env.common_step_counter
  state.last = env.common_step_counter
  progress = (env.common_step_counter - state.start) / max(ramp_steps, 1)
  alpha = min(max(progress, 0.0), 1.0)
  for act, (r_kp, r_kd), kp_dr, kd_dr in state.acts:
    f_kp = r_kp + (1.0 - r_kp) * alpha
    f_kd = r_kd + (1.0 - r_kd) * alpha
    act.set_gains(
      env_ids,
      kp=act.default_stiffness[env_ids] * kp_dr[env_ids] * f_kp,
      kd=act.default_damping[env_ids] * kd_dr[env_ids] * f_kd,
    )
  return {"alpha": torch.tensor(alpha)}
