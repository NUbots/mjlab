"""Field geometry, as in the Booster 3v3/5v5 agent (``soccer_framework/types.py``).

The adult field is 14 x 9 m; teams of four or more per side play on it scaled
1.5x (21 x 13.5 m), as the agent's ``FIELD_SCALE_LARGE`` says.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldSpec:
  length: float = 14.0
  width: float = 9.0
  goal_width: float = 2.6
  circle_radius: float = 1.5
  goal_area_length: float = 1.0
  goal_area_width: float = 4.0
  penalty_area_length: float = 3.0
  penalty_area_width: float = 6.0
  # How far past the lines a robot may go before LEAVING_THE_FIELD.
  border: float = 0.7
  large_scale: float = 1.5
  # Players per side from which the large field is used.
  large_from: int = 4
