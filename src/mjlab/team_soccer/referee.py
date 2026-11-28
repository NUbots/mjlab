"""GameController enums (v19 semantics, as ``/soccer/game_controller`` sends them)."""

from __future__ import annotations

from enum import IntEnum


class GameState(IntEnum):
  INITIAL = 0
  READY = 1
  SET = 2
  PLAYING = 3
  FINISHED = 4


class SetPlay(IntEnum):
  NONE = 0
  DIRECT_FREE_KICK = 1
  INDIRECT_FREE_KICK = 2
  PENALTY_KICK = 3
  THROW_IN = 4
  GOAL_KICK = 5
  CORNER_KICK = 6


class Penalty(IntEnum):
  NONE = 0
  ILLEGAL_POSITIONING = 1
  MOTION_IN_SET = 2
  INCAPABLE_ROBOT = 3
  LEAVING_THE_FIELD = 4
  PUSHING = 5


NO_TEAM = 255
