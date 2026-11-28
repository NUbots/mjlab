"""Fast 2D team-soccer simulator for training a decision layer over the K1 skills.

See ``policies/DECISION_LAYER_PLAN.md``. Robots are 2D bodies with the walk's speed
limits; each ball skill is a measured model of the real policy; a GameController
(v19 semantics) referee runs the match. Thousands of matches run in parallel on
the GPU.
"""

from mjlab.team_soccer.field import FieldSpec
from mjlab.team_soccer.referee import GameState, Penalty, SetPlay
from mjlab.team_soccer.sim import Intent, SkillModel, TeamSoccerSim

__all__ = [
  "FieldSpec",
  "GameState",
  "Intent",
  "Penalty",
  "SetPlay",
  "SkillModel",
  "TeamSoccerSim",
]
