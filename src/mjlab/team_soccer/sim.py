"""Batched 2D team-soccer simulator with a GameController referee.

Absolute frame: team 0 attacks +x, team 1 attacks -x. Everything a team sees or
commands is in its own team frame (own goal at -x), as the Booster agent's
``/teamN/...`` ground truth is; team 1's frame is the absolute frame turned by
180 degrees.

Each team has up to ``max_players`` slots; slot 0 is the goalkeeper. A match can
use fewer (``n_players``), and penalised robots leave the field for a while, so
teams of 1 to ``max_players`` and uneven teams are the same tensors with masks.

Actions are intents, as the agent's ``RobotCommand`` (``MoveIntent``, kick) plus
dribble, one per robot slot: ``kind`` (an :class:`Intent`) and three numbers in
[-1, 1] whose meaning depends on the kind (see :meth:`TeamSoccerSim.step`).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from enum import IntEnum

import torch

from mjlab.team_soccer.field import FieldSpec
from mjlab.team_soccer.referee import GameState, Penalty, SetPlay


class Intent(IntEnum):
  STOP = 0
  MOVE = 1  # (vx, vy, wz) body frame, scaled to the walk's limits.
  DRIBBLE = 2  # (dx, dy) team-frame direction, speed in [0, max].
  KICK = 3  # (dx, dy) team-frame direction, ball speed in [min, max].


NUM_INTENTS = len(Intent)
NUM_PARAMS = 3


@dataclass(frozen=True)
class SkillModel:
  """How the real policies behave, from policies/BENCHMARKS.md and the checks.

  Defaults: the K1 walk's limits as the Booster agent uses them; our kick v10
  (aim median ~1.6 deg, speed ~1.05x command); dribble v15 (ball speed up to
  ~1.6 m/s); receive v5 (98% trapped at up to 3.5 m/s).
  """

  robot_radius: float = 0.2
  ball_radius: float = 0.0785
  max_fwd: float = 1.1
  max_back: float = 0.4
  max_lat: float = 0.4
  max_wz: float = 1.0
  vel_tau: float = 0.3
  ball_decel: float = 0.6
  ball_restitution: float = 0.4
  # Dribble.
  dribble_max_speed: float = 1.5
  dribble_reach: float = 0.4
  dribble_cone: float = 1.2
  dribble_offset: float = 0.28
  dribble_loss_rate: float = 0.03
  steal_rate: float = 0.6
  # Kick.
  kick_min_speed: float = 2.0
  kick_max_speed: float = 7.0
  kick_speed_std: float = 0.05
  kick_aim_std_deg: float = 2.0
  kick_setup: float = 0.3
  kick_reach: float = 0.45
  kick_align: float = 0.37
  kick_windup: float = 0.5
  kick_cooldown: float = 0.8
  # Receive (trap) of a free ball by a robot that stops or dribbles.
  trap_speed: float = 3.5
  trap_prob: float = 0.95
  # Contact between robots.
  push_speed: float = 0.6
  push_foul_rate: float = 1.0
  fall_rate: float = 0.5
  get_up_time: float = 6.0


@dataclass
class SimConfig:
  num_envs: int = 1024
  max_players: int = 5
  device: str = "cuda:0"
  dt: float = 0.05
  substeps: int = 4  # Decision every substeps * dt = 0.2 s (5 Hz).
  match_seconds: float = 120.0
  ready_seconds: float = 30.0
  set_seconds: float = 2.0
  kickoff_seconds: float = 10.0
  placement_seconds: float = 2.0
  set_play_seconds: float = 30.0
  set_play_distance: float = 0.75
  penalty_seconds: float = 30.0
  field: FieldSpec = dataclasses.field(default_factory=FieldSpec)
  skills: SkillModel = dataclasses.field(default_factory=SkillModel)


def _wrap(a: torch.Tensor) -> torch.Tensor:
  return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def _rot(v: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  """Rotate 2-vectors ``v[..., 2]`` by ``yaw[...]``."""
  c, s = torch.cos(yaw), torch.sin(yaw)
  return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


class TeamSoccerSim:
  def __init__(self, cfg: SimConfig) -> None:
    self.cfg = cfg
    E, P = cfg.num_envs, cfg.max_players
    N = 2 * P
    self.E, self.P, self.N = E, P, N
    d = self.device = cfg.device
    self.team_of = (torch.arange(N, device=d) // P).expand(E, N)
    self.player_of = (torch.arange(N, device=d) % P).expand(E, N)
    z = lambda *s, dt=torch.float32: torch.zeros(*s, device=d, dtype=dt)  # noqa: E731
    self.n_players = z(E, 2, dt=torch.long)
    self.half_len = z(E)
    self.half_wid = z(E)
    self.scale = z(E)
    self.exists = z(E, N, dt=torch.bool)
    self.pos = z(E, N, 2)
    self.yaw = z(E, N)
    self.vel = z(E, N, 2)
    self.wz = z(E, N)
    self.penalty = z(E, N, dt=torch.long)
    self.penalty_timer = z(E, N)
    self.fallen_timer = z(E, N)
    self.windup = z(E, N)
    self.cooldown = z(E, N)
    self.ball_pos = z(E, 2)
    self.ball_vel = z(E, 2)
    self.dribbler = torch.full((E,), -1, device=d, dtype=torch.long)
    self.last_touch = torch.full((E,), -1, device=d, dtype=torch.long)
    self.state = z(E, dt=torch.long)
    self.set_play = z(E, dt=torch.long)
    self.kicking_team = torch.full((E,), -1, device=d, dtype=torch.long)
    self.secondary = z(E)
    self.stopped = z(E)  # Seconds of ball placement left; > 0 means stopped.
    self.secs_remaining = z(E)
    self.score = z(E, 2, dt=torch.long)
    self.set_play_spot = z(E, 2)
    self.kind = z(E, N, dt=torch.long)
    self.params = z(E, N, NUM_PARAMS)
    # Events of the last step, for rewards and logs.
    self.ev_goal = z(E, 2)
    self.ev_penalty = z(E, 2)
    self.ev_fall = z(E, 2)
    self.ev_touch = z(E, 2)
    # Penalties given since construction, by kind (for logs).
    self.penalty_counts = torch.zeros(len(Penalty), device=d)
    self.done = z(E, dt=torch.bool)
    self.reset(torch.arange(E, device=d))

  # -- frames -------------------------------------------------------------------

  def _team_sign(self, team: int) -> float:
    return 1.0 if team == 0 else -1.0

  def to_team(self, v: torch.Tensor, team: int) -> torch.Tensor:
    """Absolute positions or vectors -> team frame (team 1: turned 180 deg)."""
    return v * self._team_sign(team)

  # -- reset --------------------------------------------------------------------

  def reset(
    self,
    env_ids: torch.Tensor,
    n_players: torch.Tensor | None = None,
    kickoff: bool | torch.Tensor = False,
  ) -> None:
    """Start new matches in ``env_ids``.

    ``n_players`` [len(env_ids), 2] sets each side's size (default: full).
    ``kickoff``: start from READY with a kick-off, else from open play with
    robots and ball at random spots.
    """
    cfg, P, d = self.cfg, self.P, self.device
    n = len(env_ids)
    if n == 0:
      return
    if n_players is None:
      n_players = torch.full((n, 2), P, device=d, dtype=torch.long)
    self.n_players[env_ids] = n_players
    large = n_players.max(-1).values >= cfg.field.large_from
    scale = torch.where(large, cfg.field.large_scale, 1.0)
    self.scale[env_ids] = scale
    L = self.half_len[env_ids] = cfg.field.length / 2 * scale
    W = self.half_wid[env_ids] = cfg.field.width / 2 * scale
    slot = torch.arange(P, device=d)
    exists = torch.cat(
      [slot[None] < n_players[:, :1], slot[None] < n_players[:, 1:]], -1
    )
    self.exists[env_ids] = exists
    # Robots anywhere on their own half (kick-off) or the whole field.
    if isinstance(kickoff, bool):
      kickoff = torch.full((n,), kickoff, device=d, dtype=torch.bool)
    u = torch.rand(n, self.N, 2, device=d)
    x_own = -(0.3 + u[..., 0] * 0.9) * L[:, None]
    x_any = (u[..., 0] * 2 - 1) * 0.9 * L[:, None]
    x = torch.where(kickoff[:, None], x_own, x_any)
    y = (u[..., 1] * 2 - 1) * 0.85 * W[:, None]
    sign = torch.where(self.team_of[env_ids] == 0, 1.0, -1.0)
    # Goalkeepers start in their goal.
    keeper = self.player_of[env_ids] == 0
    x = torch.where(keeper, -0.92 * L[:, None], x)
    y = torch.where(keeper, y * 0.15, y)
    self.pos[env_ids] = torch.stack([x, y], -1) * sign[..., None]
    self.yaw[env_ids] = (
      torch.where(self.team_of[env_ids] == 0, 0.0, math.pi)
      + (torch.rand(n, self.N, device=d) - 0.5) * 2.0
    )
    for t in (self.vel, self.wz, self.penalty_timer, self.fallen_timer, self.windup):
      t[env_ids] = 0
    self.cooldown[env_ids] = 0
    self.penalty[env_ids] = Penalty.NONE
    ub = torch.rand(n, 2, device=d) * 2 - 1
    ball = torch.stack([ub[:, 0] * 0.8 * L, ub[:, 1] * 0.8 * W], -1)
    self.ball_pos[env_ids] = torch.where(kickoff[:, None], 0.0, ball)
    self.ball_vel[env_ids] = 0
    self.dribbler[env_ids] = -1
    self.last_touch[env_ids] = -1
    self.state[env_ids] = torch.where(kickoff, GameState.READY, GameState.PLAYING)
    self.set_play[env_ids] = SetPlay.NONE
    self.kicking_team[env_ids] = torch.where(
      kickoff, torch.randint(0, 2, (n,), device=d), -1
    )
    self.secondary[env_ids] = torch.where(kickoff, cfg.ready_seconds, 0.0)
    self.stopped[env_ids] = 0
    self.secs_remaining[env_ids] = cfg.match_seconds
    self.score[env_ids] = 0
    self.kind[env_ids] = Intent.STOP
    self.params[env_ids] = 0
    self.done[env_ids] = False

  # -- queries ------------------------------------------------------------------

  @property
  def on_field(self) -> torch.Tensor:
    """Slots taking part right now: used and not penalised."""
    return self.exists & (self.penalty == Penalty.NONE)

  @property
  def able(self) -> torch.Tensor:
    """On the field and standing."""
    return self.on_field & (self.fallen_timer <= 0)

  @property
  def ball_live(self) -> torch.Tensor:
    return (self.state == GameState.PLAYING) & (self.stopped <= 0)

  # -- step ---------------------------------------------------------------------

  def step(self, kind: torch.Tensor, params: torch.Tensor) -> dict[str, torch.Tensor]:
    """Advance one decision (``substeps`` physics steps).

    ``kind`` [E, N] (an :class:`Intent` per slot, team 0's slots first) and
    ``params`` [E, N, 3] in [-1, 1], each in its team's frame:

    - MOVE: body-frame (vx, vy, wz) as fractions of the walk's limits.
    - DRIBBLE: (dx, dy) the wanted ball direction, p2 the speed (-1 -> 0,
      1 -> max). Without the ball, the robot goes to it.
    - KICK: (dx, dy) the direction, p2 the ball speed (-1 -> min, 1 -> max).
      The robot walks behind the ball, lines up and kicks (like boosteros'
      SoccerKickManager).

    Returns the events of the step and ``done``.
    """
    self.kind = kind.clone()
    # Team 1's directions are in its frame: turn them to the absolute frame.
    p = params.clamp(-1, 1).clone()
    flip = (self.team_of == 1) & (kind != Intent.MOVE)
    p[..., :2] = torch.where(flip[..., None], -p[..., :2], p[..., :2])
    self.params = p
    for t in (self.ev_goal, self.ev_penalty, self.ev_fall, self.ev_touch):
      t.zero_()
    for _ in range(self.cfg.substeps):
      self._physics(self.cfg.dt)
      self._referee(self.cfg.dt)
    done = self.state == GameState.FINISHED
    self.done = done
    return {
      "goal": self.ev_goal.clone(),
      "penalty": self.ev_penalty.clone(),
      "fall": self.ev_fall.clone(),
      "touch": self.ev_touch.clone(),
      "done": done.clone(),
    }

  # -- physics ------------------------------------------------------------------

  def _goto(
    self, target: torch.Tensor, face: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Body-frame velocity and turn rate walking to ``target``, facing ``face``
    when close (like the Booster agent's MotionController)."""
    s = self.cfg.skills
    d = target - self.pos
    dist = d.norm(dim=-1)
    heading_to = torch.atan2(d[..., 1], d[..., 0])
    want_yaw = torch.where(dist > 0.6, heading_to, face)
    err = _wrap(want_yaw - self.yaw)
    wz = (2.0 * err).clamp(-s.max_wz, s.max_wz)
    v_world = (
      d / dist.clamp_min(1e-6)[..., None] * (1.5 * dist).clamp(max=s.max_fwd)[..., None]
    )
    v_body = _rot(v_world, -self.yaw)
    # A biped walks forwards: far from the target, slow down until facing it.
    far = dist > 0.6
    v_body[..., 0] = torch.where(
      far, v_body[..., 0] * torch.cos(err).clamp_min(0.0), v_body[..., 0]
    )
    return v_body, wz

  def _physics(self, dt: float) -> None:
    s, E, N = self.cfg.skills, self.E, self.N
    d = self.device
    kind, p = self.kind, self.params
    able = self.able
    live = self.ball_live
    # Ball direction and speed asked by dribble and kick.
    direction = torch.atan2(p[..., 1], p[..., 0])
    dir_vec = torch.stack([torch.cos(direction), torch.sin(direction)], -1)
    ball = self.ball_pos[:, None]
    to_ball = ball - self.pos
    dist_ball = to_ball.norm(dim=-1)
    ball_bearing = _wrap(torch.atan2(to_ball[..., 1], to_ball[..., 0]) - self.yaw)

    # MOVE.
    v_body = torch.stack(
      [
        torch.where(p[..., 0] > 0, p[..., 0] * s.max_fwd, p[..., 0] * s.max_back),
        p[..., 1] * s.max_lat,
      ],
      -1,
    )
    wz = p[..., 2] * s.max_wz
    # DRIBBLE and KICK without the ball: walk behind it along the direction.
    behind = ball - dir_vec * s.kick_setup
    g_v, g_wz = self._goto(behind, direction)
    is_drib = kind == Intent.DRIBBLE
    is_kick = kind == Intent.KICK
    v_body = torch.where((is_drib | is_kick)[..., None], g_v, v_body)
    wz = torch.where(is_drib | is_kick, g_wz, wz)

    # Dribble possession: the closest able dribbler with the ball in front.
    can_drib = (
      is_drib
      & able
      & live[:, None]
      & (dist_ball < s.dribble_reach)
      & (ball_bearing.abs() < s.dribble_cone)
    )
    cost = torch.where(can_drib, dist_ball, torch.inf)
    best = cost.argmin(-1)
    has = torch.isfinite(cost.gather(1, best[:, None]))[:, 0]
    self.dribbler = torch.where(has, best, -1)
    drib_mask = torch.zeros(E, N, device=d, dtype=torch.bool)
    drib_mask[has, best[has]] = True
    speed = (p[..., 2] + 1) / 2 * s.dribble_max_speed
    head_err = _wrap(direction - self.yaw)
    d_v_world = dir_vec * (speed * torch.cos(head_err).clamp(0.3, 1.0))[..., None]
    d_v_body = _rot(d_v_world, -self.yaw)
    d_wz = (2.0 * head_err).clamp(-s.max_wz, s.max_wz) * (speed > 0.05)
    v_body = torch.where(drib_mask[..., None], d_v_body, v_body)
    wz = torch.where(drib_mask, d_wz, wz)

    # Kick: lined up behind the ball -> wind up -> strike.
    lined = (
      is_kick
      & able
      & live[:, None]
      & (dist_ball < s.kick_reach)
      & (_wrap(direction - self.yaw).abs() < s.kick_align)
      & (ball_bearing.abs() < 0.8)
      & (self.cooldown <= 0)
    )
    self.windup = torch.where(lined, self.windup + dt, 0.0)
    v_body = torch.where(lined[..., None], 0.0, v_body)
    wz = torch.where(lined, 0.0, wz)
    strike = lined & (self.windup >= s.kick_windup)
    if strike.any():
      # One kicker per ball: the first that is ready.
      first = strike.float().argmax(-1)
      any_k = strike.any(-1)
      e = any_k.nonzero()[:, 0]
      k = first[e]
      kick_speed = s.kick_min_speed + (p[e, k, 2] + 1) / 2 * (
        s.kick_max_speed - s.kick_min_speed
      )
      kick_speed = kick_speed * (1 + s.kick_speed_std * torch.randn_like(kick_speed))
      aim = direction[e, k] + math.radians(s.kick_aim_std_deg) * torch.randn_like(
        kick_speed
      )
      self.ball_vel[e] = (
        torch.stack([torch.cos(aim), torch.sin(aim)], -1) * (kick_speed[:, None])
      )
      self.windup[e, k] = 0
      self.cooldown[e, k] = s.kick_cooldown
      self._touch(e, self.team_of[e, k])
      self.dribbler[e] = -1
      drib_mask[e] = False
    self.cooldown = (self.cooldown - dt).clamp_min(0)

    # STOP, unable robots, and nothing outside READY/PLAYING.
    moving_state = (self.state == GameState.READY) | (self.state == GameState.PLAYING)
    still = (kind == Intent.STOP) | ~able | ~moving_state[:, None]
    v_body = torch.where(still[..., None], 0.0, v_body)
    wz = torch.where(still, 0.0, wz)
    v_body = torch.stack(
      [
        v_body[..., 0].clamp(-s.max_back, s.max_fwd),
        v_body[..., 1].clamp(-s.max_lat, s.max_lat),
      ],
      -1,
    )

    # Walk: first-order response, then integrate.
    a = min(1.0, dt / s.vel_tau)
    self.vel = self.vel + (_rot(v_body, self.yaw) - self.vel) * a
    self.wz = self.wz + (wz - self.wz) * a
    self.vel = torch.where(self.able[..., None], self.vel, 0.0)
    self.wz = torch.where(self.able, self.wz, 0.0)
    self.pos = self.pos + self.vel * dt
    self.yaw = _wrap(self.yaw + self.wz * dt)

    self._robot_contacts(dt)
    self._ball(dt, drib_mask)

  def _robot_contacts(self, dt: float) -> None:
    s = self.cfg.skills
    on = self.on_field
    diff = self.pos[:, :, None] - self.pos[:, None]  # i - j
    dist = diff.norm(dim=-1)
    pair = (
      on[:, :, None]
      & on[:, None]
      & ~torch.eye(self.N, dtype=torch.bool, device=self.device)
    )
    overlap = (2 * s.robot_radius - dist).clamp_min(0) * pair
    n = diff / dist.clamp_min(1e-6)[..., None]
    self.pos = self.pos + (n * overlap[..., None] / 2).sum(2)
    # Closing speed along the line between them; the one moving in pushes.
    touching = overlap > 0
    approach = -(self.vel[:, :, None] * n).sum(-1)  # i's speed towards j
    opponents = self.team_of[:, :, None] != self.team_of[:, None]
    hard = touching & opponents & (approach > s.push_speed)
    pushing = hard.any(-1)
    pushed = hard.any(1)
    r = torch.rand_like(self.wz)
    foul = pushing & (r < s.push_foul_rate * dt) & self.ball_live[:, None]
    fall = pushed & (torch.rand_like(r) < s.fall_rate * dt) & (self.fallen_timer <= 0)
    if fall.any():
      self.fallen_timer = torch.where(fall, s.get_up_time, self.fallen_timer)
      self.ev_fall += torch.stack(
        [(fall & (self.team_of == t)).sum(-1).float() for t in (0, 1)], -1
      )
    if foul.any():
      self._penalise(foul, Penalty.PUSHING)
    self.fallen_timer = (self.fallen_timer - dt).clamp_min(0)

  def _ball(self, dt: float, drib_mask: torch.Tensor) -> None:
    s = self.cfg.skills
    E = self.E
    live = self.ball_live
    has = self.dribbler >= 0
    e_idx = torch.arange(E, device=self.device)
    k = self.dribbler.clamp_min(0)
    # Dribbled ball: carried in front of the robot; sometimes lost; opponents
    # close to it can knock it loose.
    if has.any():
      fwd = torch.stack(
        [torch.cos(self.yaw[e_idx, k]), torch.sin(self.yaw[e_idx, k])], -1
      )
      carried = self.pos[e_idx, k] + fwd * s.dribble_offset
      self.ball_pos = torch.where(has[:, None], carried, self.ball_pos)
      self.ball_vel = torch.where(has[:, None], self.vel[e_idx, k], self.ball_vel)
      self._touch(has.nonzero()[:, 0], self.team_of[has, k[has]])
      opp = (self.team_of != self.team_of[e_idx, k][:, None]) & self.able
      near = ((self.pos - self.ball_pos[:, None]).norm(dim=-1) < 0.45) & opp
      turn = self.wz[e_idx, k].abs()
      rate = s.dribble_loss_rate * (1 + 3 * turn) + s.steal_rate * near.any(-1)
      lose = has & (torch.rand(E, device=self.device) < rate * dt)
      if lose.any():
        ang = self.yaw[e_idx, k] + (torch.rand(E, device=self.device) - 0.5) * 2.0
        knock = torch.stack([torch.cos(ang), torch.sin(ang)], -1) * 0.8
        self.ball_vel = torch.where(lose[:, None], self.ball_vel + knock, self.ball_vel)
        self.ball_pos = torch.where(
          lose[:, None], self.ball_pos + knock * 0.15, self.ball_pos
        )
        self.dribbler = torch.where(lose, -1, self.dribbler)
    free = ~(self.dribbler >= 0) & live
    # Free ball: roll with friction.
    sp = self.ball_vel.norm(dim=-1, keepdim=True)
    decel = (s.ball_decel * dt / sp.clamp_min(1e-6)).clamp(max=1.0)
    new_vel = self.ball_vel * (1 - decel)
    self.ball_vel = torch.where(free[:, None], new_vel, self.ball_vel)
    self.ball_pos = torch.where(
      free[:, None], self.ball_pos + self.ball_vel * dt, self.ball_pos
    )
    # Hold the ball still while not live.
    self.ball_vel = torch.where(live[:, None], self.ball_vel, 0.0)
    # Free ball against robots: trapped by a robot that is stopping or
    # dribbling, else bounced.
    reach = s.robot_radius + s.ball_radius
    for j in range(self.N):
      d = self.ball_pos - self.pos[:, j]
      dist = d.norm(dim=-1)
      hit = free & self.on_field[:, j] & (dist < reach)
      if not hit.any():
        continue
      n = d / dist.clamp_min(1e-6)[:, None]
      rel = self.ball_vel - self.vel[:, j]
      vn = (rel * n).sum(-1)
      kind = self.kind[:, j]
      wants = ((kind == Intent.STOP) | (kind == Intent.DRIBBLE)) & self.able[:, j]
      trap = (
        hit
        & wants
        & (rel.norm(dim=-1) < s.trap_speed)
        & (torch.rand(E, device=self.device) < s.trap_prob)
      )
      bounce = hit & ~trap & (vn < 0)
      refl = rel - (1 + s.ball_restitution) * vn[:, None] * n + self.vel[:, j]
      self.ball_vel = torch.where(trap[:, None], self.vel[:, j], self.ball_vel)
      self.ball_vel = torch.where(bounce[:, None], refl, self.ball_vel)
      self.ball_pos = torch.where(
        hit[:, None], self.pos[:, j] + n * reach, self.ball_pos
      )
      touched = hit.nonzero()[:, 0]
      self._touch(touched, self.team_of[touched, j])

  def _touch(self, e: torch.Tensor, team: torch.Tensor) -> None:
    if len(e) == 0:
      return
    self.last_touch[e] = team
    self.ev_touch[e, team] += 1
    # A set play ends when the kicking team plays the ball.
    ends = (self.set_play[e] != SetPlay.NONE) & (self.kicking_team[e] == team)
    ends |= (
      (self.state[e] == GameState.PLAYING)
      & (self.kicking_team[e] >= 0)
      & (self.set_play[e] == SetPlay.NONE)
    )
    ee = e[ends & (self.stopped[e] <= 0)]
    self.set_play[ee] = SetPlay.NONE
    self.kicking_team[ee] = -1
    self.secondary[ee] = 0

  # -- referee ------------------------------------------------------------------

  def _penalise(self, mask: torch.Tensor, kind: Penalty) -> None:
    mask = mask & self.on_field
    if not mask.any():
      return
    self.penalty_counts[int(kind)] += mask.sum()
    self.penalty = torch.where(mask, int(kind), self.penalty)
    self.penalty_timer = torch.where(mask, self.cfg.penalty_seconds, self.penalty_timer)
    self.ev_penalty += torch.stack(
      [(mask & (self.team_of == t)).sum(-1).float() for t in (0, 1)], -1
    )
    # Off the field, beside it, out of the way.
    park_x = self.player_of.float() * 0.6 - 1.2
    park = torch.stack([park_x, self.half_wid[:, None] + 3.0 + self.team_of], -1)
    self.pos = torch.where(mask[..., None], park, self.pos)
    self.vel = torch.where(mask[..., None], 0.0, self.vel)
    lost = mask.gather(1, self.dribbler.clamp_min(0)[:, None])[:, 0]
    self.dribbler = torch.where(lost & (self.dribbler >= 0), -1, self.dribbler)

  def _referee(self, dt: float) -> None:
    cfg = self.cfg
    st = self.state
    L, W = self.half_len, self.half_wid
    team_sign = torch.where(self.team_of == 0, 1.0, -1.0)

    # Penalties run out: back on at the touchline in the own half.
    self.penalty_timer = (self.penalty_timer - dt).clamp_min(0)
    back = (self.penalty != Penalty.NONE) & (self.penalty_timer <= 0)
    if back.any():
      side = torch.where(torch.rand_like(self.yaw) < 0.5, 1.0, -1.0)
      x = -0.5 * L[:, None] * team_sign
      y = side * W[:, None]
      self.pos = torch.where(
        back[..., None], torch.stack([x.expand_as(y), y], -1), self.pos
      )
      self.yaw = torch.where(back, -side * math.pi / 2, self.yaw)
      self.penalty = torch.where(back, int(Penalty.NONE), self.penalty)

    # READY: robots walk to their positions; the ball waits at the centre.
    ready = st == GameState.READY
    self.ball_pos = torch.where(ready[:, None], 0.0, self.ball_pos)
    self.secondary = torch.where(ready, self.secondary - dt, self.secondary)
    x_team = self.pos[..., 0] * team_sign
    in_circle = self.pos.norm(dim=-1) < cfg.field.circle_radius * self.scale[:, None]
    defending = (self.team_of != self.kicking_team[:, None]) & (
      self.kicking_team[:, None] >= 0
    )
    illegal = self.on_field & ((x_team > 0.05) | (in_circle & defending))
    settled = ((self.vel.norm(dim=-1) < 0.05) | ~self.on_field).all(-1)
    elapsed = cfg.ready_seconds - self.secondary
    to_set = ready & (
      (self.secondary <= 0) | (settled & ~illegal.any(-1) & (elapsed > 3))
    )
    if to_set.any():
      self._penalise(illegal & to_set[:, None], Penalty.ILLEGAL_POSITIONING)
      self.state = torch.where(to_set, int(GameState.SET), self.state)
      self.secondary = torch.where(to_set, cfg.set_seconds, self.secondary)

    # SET: nobody may move; then PLAYING with the kick-off.
    st = self.state
    in_set = st == GameState.SET
    self.secondary = torch.where(in_set, self.secondary - dt, self.secondary)
    moving = (
      (self.vel.norm(dim=-1) > 0.15)
      & in_set[:, None]
      & (self.secondary < cfg.set_seconds - 0.6)[:, None]
    )
    if moving.any():
      self._penalise(moving, Penalty.MOTION_IN_SET)
    go = in_set & (self.secondary <= 0)
    self.state = torch.where(go, int(GameState.PLAYING), self.state)
    self.secondary = torch.where(go, cfg.kickoff_seconds, self.secondary)

    # PLAYING.
    playing = self.state == GameState.PLAYING
    self.secs_remaining = torch.where(
      playing, self.secs_remaining - dt, self.secs_remaining
    )
    finished = playing & (self.secs_remaining <= 0)
    self.state = torch.where(finished, int(GameState.FINISHED), self.state)
    # Ball placement, then the set play (or kick-off) window.
    placing = playing & (self.stopped > 0)
    self.stopped = (self.stopped - dt * playing).clamp_min(0)
    self.ball_pos = torch.where(placing[:, None], self.set_play_spot, self.ball_pos)
    window = playing & ~placing & (self.kicking_team >= 0)
    self.secondary = torch.where(window, self.secondary - dt, self.secondary)
    expired = window & (self.secondary <= 0)
    self.set_play = torch.where(expired, int(SetPlay.NONE), self.set_play)
    self.kicking_team = torch.where(expired, -1, self.kicking_team)
    # During a set play the other team keeps its distance: a robot is
    # penalised for closing in on the ball, or for still being too close 3 s
    # after the ball was placed (time to step away).
    if (window & (self.set_play != SetPlay.NONE)).any():
      to_ball = self.ball_pos[:, None] - self.pos
      dist = to_ball.norm(dim=-1)
      closing = (self.vel * to_ball).sum(-1) / dist.clamp_min(1e-6) > 0.1
      late = (self.secondary < cfg.set_play_seconds - 3.0)[:, None]
      intrude = (
        (dist < cfg.set_play_distance)
        & (closing | late)
        & (window & (self.set_play != SetPlay.NONE))[:, None]
        & (self.team_of != self.kicking_team[:, None])
      )
      self._penalise(intrude, Penalty.ILLEGAL_POSITIONING)

    live = self.ball_live
    bx, by = self.ball_pos[:, 0], self.ball_pos[:, 1]
    gw = self.cfg.field.goal_width / 2 * self.scale
    over_end = live & (bx.abs() > L)
    goal = over_end & (by.abs() < gw)
    if goal.any():
      scorer = (bx < 0).long()  # Ball past +x: team 0 scored.
      e = goal.nonzero()[:, 0]
      self.score[e, scorer[e]] += 1
      self.ev_goal[e, scorer[e]] += 1
      self.ev_goal[e, 1 - scorer[e]] -= 1
      self.state[e] = GameState.READY
      self.kicking_team[e] = 1 - scorer[e]
      self.set_play[e] = SetPlay.NONE
      self.secondary[e] = cfg.ready_seconds
      self.ball_pos[e] = 0
      self.ball_vel[e] = 0
      self.dribbler[e] = -1
    out_end = over_end & ~goal
    out_side = live & ~over_end & (by.abs() > W + self.cfg.skills.ball_radius)
    if (out_end | out_side).any():
      last = self.last_touch
      rand_team = torch.randint(0, 2, last.shape, device=self.device)
      last = torch.where(last >= 0, last, rand_team)
      # Side line: throw-in to the other team, on the line where it left.
      throw_spot = torch.stack(
        [bx.clamp(-L + 0.3, L - 0.3), torch.sign(by) * (W - 0.3)], -1
      )
      # End line of team d's goal (d = 0 at -x): corner if d touched it last.
      defender = (bx > 0).long()
      corner = last == defender
      attacker = 1 - defender
      ex = torch.sign(bx) * (L - 0.3)
      corner_spot = torch.stack([ex, torch.sign(by) * (W - 0.3)], -1)
      ga = self.cfg.field
      gk_spot = torch.stack(
        [
          torch.sign(bx) * (L - ga.goal_area_length * self.scale),
          torch.sign(by) * ga.goal_area_width / 2 * self.scale,
        ],
        -1,
      )
      spot = torch.where(
        out_side[:, None],
        throw_spot,
        torch.where(corner[:, None], corner_spot, gk_spot),
      )
      kicking = torch.where(out_side, 1 - last, torch.where(corner, attacker, defender))
      play = torch.where(
        out_side,
        int(SetPlay.THROW_IN),
        torch.where(corner, int(SetPlay.CORNER_KICK), int(SetPlay.GOAL_KICK)),
      )
      m = out_end | out_side
      self.set_play = torch.where(m, play, self.set_play)
      self.kicking_team = torch.where(m, kicking, self.kicking_team)
      self.set_play_spot = torch.where(m[:, None], spot, self.set_play_spot)
      self.ball_pos = torch.where(m[:, None], spot, self.ball_pos)
      self.ball_vel = torch.where(m[:, None], 0.0, self.ball_vel)
      self.stopped = torch.where(m, cfg.placement_seconds, self.stopped)
      self.secondary = torch.where(m, cfg.set_play_seconds, self.secondary)
      self.dribbler = torch.where(m, -1, self.dribbler)

    # Leaving the field.
    out = self.on_field & (
      (self.pos[..., 0].abs() > L[:, None] + cfg.field.border)
      | (self.pos[..., 1].abs() > W[:, None] + cfg.field.border)
    )
    if out.any():
      self._penalise(out, Penalty.LEAVING_THE_FIELD)

  # -- observations -------------------------------------------------------------

  def gc_features(self, team: int) -> torch.Tensor:
    """GameController state from ``team``'s side, as the JSON would give it."""
    E = self.E
    f = [
      torch.nn.functional.one_hot(self.state, len(GameState)).float(),
      torch.nn.functional.one_hot(self.set_play, len(SetPlay)).float(),
      (self.kicking_team == team).float()[:, None],
      (self.kicking_team == 1 - team).float()[:, None],
      (self.secondary / 30.0)[:, None],
      (self.stopped > 0).float()[:, None],
      (self.secs_remaining / 600.0)[:, None],
      ((self.score[:, team] - self.score[:, 1 - team]).float().clamp(-3, 3) / 3)[
        :, None
      ],
      (self.n_players[:, team].float() / self.P)[:, None],
      (self.n_players[:, 1 - team].float() / self.P)[:, None],
      (self.scale - 1)[:, None],
    ]
    out = torch.cat(f, -1)
    assert out.shape[0] == E
    return out

  def observe(self, team: int) -> dict[str, torch.Tensor]:
    """Per-robot observations for ``team``, each in its own robot's frame.

    ``self`` [E, P, F]: ball, own motion, field position, goals, own status and
    the GameController features. ``mates`` / ``opps`` [E, P, P, 8]: every other
    robot relative to this one, with ``*_mask`` for slots that are on the field.
    ``actor`` [E, P]: slots this team can command (on the field).
    """
    P, s = self.P, self.cfg.skills
    sign = self._team_sign(team)
    own = slice(team * P, (team + 1) * P)
    other = slice((1 - team) * P, (2 - team) * P)
    pos, yaw = self.pos * sign, _wrap(self.yaw + (0 if team == 0 else math.pi))
    vel = self.vel * sign
    ball, bvel = self.ball_pos * sign, self.ball_vel * sign
    L, W = self.half_len[:, None], self.half_wid[:, None]
    me_pos, me_yaw = pos[:, own], yaw[:, own]

    def ego(v: torch.Tensor) -> torch.Tensor:
      return _rot(v, -me_yaw)

    zero = torch.zeros_like(L)
    opp_goal = torch.stack([L, zero], -1).expand(-1, P, -1)
    own_goal = torch.stack([-L, zero], -1).expand(-1, P, -1)
    gc = self.gc_features(team)[:, None].expand(-1, P, -1)
    me = [
      ego(ball[:, None] - me_pos) / 5.0,
      ego(bvel[:, None].expand(-1, P, -1)) / 3.0,
      ego(vel[:, own]) / s.max_fwd,
      self.wz[:, own, None] / s.max_wz,
      me_pos[..., :1] / L[..., None],
      me_pos[..., 1:] / W[..., None],
      torch.cos(me_yaw)[..., None],
      torch.sin(me_yaw)[..., None],
      ego(opp_goal - me_pos) / 10.0,
      ego(own_goal - me_pos) / 10.0,
      (self.fallen_timer[:, own] > 0).float()[..., None],
      (
        self.dribbler[:, None] == torch.arange(P, device=self.device)[None] + team * P
      ).float()[..., None],
      (self.player_of[:, own] == 0).float()[..., None],
      gc,
    ]
    me_f = torch.cat(me, -1)

    def rel(sl: slice) -> torch.Tensor:
      d = pos[:, None, sl] - me_pos[:, :, None]
      dv = vel[:, None, sl] - vel[:, own][:, :, None]
      ry = yaw[:, None, sl] - me_yaw[:, :, None]
      yy = me_yaw[:, :, None].expand(-1, -1, P)
      return torch.cat(
        [
          _rot(d, -yy) / 5.0,
          _rot(dv, -yy) / s.max_fwd,
          torch.cos(ry)[..., None],
          torch.sin(ry)[..., None],
          (self.fallen_timer[:, None, sl] > 0).float().expand(-1, P, -1)[..., None],
          (self.player_of[:, None, sl] == 0).float().expand(-1, P, -1)[..., None],
        ],
        -1,
      )

    on = self.on_field
    eye = torch.eye(P, dtype=torch.bool, device=self.device)
    return {
      "self": me_f,
      "mates": rel(own),
      "mates_mask": on[:, None, own].expand(-1, P, -1) & ~eye,
      "opps": rel(other),
      "opps_mask": on[:, None, other].expand(-1, P, -1),
      "actor": on[:, own],
    }
