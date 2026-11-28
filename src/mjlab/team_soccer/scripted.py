"""A scripted team in the 2D sim, after the Booster agent's default playbook.

Roles as in ``test3v3_5v5/src/play/default_roles.py``: one chaser (the robot
best placed to reach the ball), a goalkeeper (slot 0) and supporters holding
spots behind the ball. READY: kick-off formation. Opponent set play: keep away
from the ball. It is the first opponent of the learnt decision layer and the
score to beat (curriculum stage 0, ``policies/DECISION_LAYER_PLAN.md``).
"""

from __future__ import annotations

import torch

from mjlab.team_soccer.referee import GameState
from mjlab.team_soccer.sim import Intent, TeamSoccerSim


def scripted_team(
  sim: TeamSoccerSim, team: int, dribble: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
  """Intents for ``team``'s slots: (kind [E, P], params [E, P, 3]), team frame."""
  E, P, d = sim.E, sim.P, sim.device
  s = sim.cfg.skills
  sign = 1.0 if team == 0 else -1.0
  own = slice(team * P, (team + 1) * P)
  pos = sim.pos[:, own] * sign
  able = sim.able[:, own]
  ball = sim.ball_pos * sign
  L, W = sim.half_len, sim.half_wid
  gw = sim.cfg.field.goal_width / 2 * sim.scale
  player = torch.arange(P, device=d).expand(E, P)
  ours = sim.kicking_team == team
  theirs = sim.kicking_team == 1 - team

  # Chaser: closest able field player to the ball (the keeper only near its goal).
  dist = (pos - ball[:, None]).norm(dim=-1)
  in_box = (ball[:, 0] < -L + 3.0 * sim.scale) & (ball[:, 1].abs() < 3.0 * sim.scale)
  alone = sim.n_players[:, team] == 1
  allowed = able & ((player > 0) | in_box[:, None] | alone[:, None])
  chaser = torch.where(allowed, dist, torch.inf).argmin(-1)
  is_chaser = (player == chaser[:, None]) & allowed.any(-1)[:, None]

  # Supporters: spots behind the ball, spread across the field.
  rank = torch.cumsum((~is_chaser & (player > 0)).long(), -1) - 1
  side = torch.where(rank % 2 == 0, 1.0, -1.0)
  sx = (ball[:, None, 0] - 2.0 - 1.5 * (rank // 2)).clamp(
    -0.7 * L[:, None], 0.6 * L[:, None]
  )
  sy = (side * (1.5 + 1.2 * (rank // 2).float())).clamp(
    -0.85 * W[:, None], 0.85 * W[:, None]
  )
  target = torch.stack([sx, sy], -1)
  # Goalkeeper on its line, between the ball and the goal centre.
  gk = torch.stack([-0.9 * L, (ball[:, 1] * 0.4).clamp(-gw, gw)], -1)[:, None].expand(
    -1, P, -1
  )
  target = torch.where((player == 0)[..., None], gk, target)

  # READY: kick-off formation (in own half; outside the circle unless kicking).
  circle = sim.cfg.field.circle_radius * sim.scale
  ready_x = torch.where(rank % 2 == 0, -0.25 * L[:, None], -0.5 * L[:, None]).expand(
    E, P
  )
  ready_y = (side * (1.0 + 1.0 * (rank // 2).float())).clamp(
    -0.8 * W[:, None], 0.8 * W[:, None]
  )
  kicker = (player == 1) & ours[:, None]
  ready_x = torch.where(kicker, -0.3, ready_x)
  ready_x = torch.where(
    ~kicker & (player > 0), torch.minimum(ready_x, -circle[:, None] - 0.4), ready_x
  )
  ready_y = torch.where(kicker, 0.0, ready_y)
  ready_t = torch.stack([ready_x, ready_y], -1)
  ready_t = torch.where((player == 0)[..., None], gk, ready_t)
  in_ready = sim.state == GameState.READY
  target = torch.where(in_ready[:, None, None], ready_t, target)

  # Their set play: everyone at least 1.2 m from the ball.
  away = target - ball[:, None]
  ad = away.norm(dim=-1, keepdim=True).clamp_min(1e-3)
  keep = theirs[:, None, None] & (ad < 1.2)
  target = torch.where(keep, ball[:, None] + away / ad * 1.2, target)
  # Too close already: step straight back from the ball first.
  back = pos - ball[:, None]
  near = back.norm(dim=-1, keepdim=True)
  back = back / near.clamp_min(1e-3)
  # By a line, lean the way back into the field so the spot stays inside.
  inward = torch.stack(
    [
      -torch.sign(ball[:, 0]) * (ball[:, 0].abs() > L - 1.0),
      -torch.sign(ball[:, 1]) * (ball[:, 1].abs() > W - 1.0),
    ],
    -1,
  )[:, None]
  back = back + 1.5 * inward
  bd = back.norm(dim=-1, keepdim=True).clamp_min(1e-3)
  retreat = theirs[:, None, None] & (near < 1.3)
  target = torch.where(retreat, ball[:, None] + back / bd * 1.6, target)
  # Never ask for a spot outside the lines.
  target = torch.stack(
    [
      target[..., 0].clamp(-L[:, None] + 0.2, L[:, None] - 0.2),
      target[..., 1].clamp(-W[:, None] + 0.3, W[:, None] - 0.3),
    ],
    -1,
  )

  # Walk there, facing the ball (team frame -> absolute for the sim's _goto).
  face_abs = torch.atan2(
    (ball[:, None] - pos)[..., 1] * sign, (ball[:, None] - pos)[..., 0] * sign
  )
  full_t = sim.pos.clone()
  full_f = sim.yaw.clone()
  full_t[:, own] = target * sign
  full_f[:, own] = face_abs
  v_body, wz = sim._goto(full_t, full_f)
  v_body, wz = v_body[:, own], wz[:, own]
  params = torch.stack(
    [
      torch.where(
        v_body[..., 0] > 0, v_body[..., 0] / s.max_fwd, v_body[..., 0] / s.max_back
      ),
      v_body[..., 1] / s.max_lat,
      wz / s.max_wz,
    ],
    -1,
  )
  close = (target - pos).norm(dim=-1) < 0.15
  kind = torch.where(close, int(Intent.STOP), int(Intent.MOVE))

  # Chaser in play (not their set play): shoot when near, else dribble or kick
  # forward. Aim at the goal, between the posts.
  playing = (sim.state == GameState.PLAYING) & ~theirs
  goal = torch.stack([L, torch.zeros_like(L)], -1)
  to_goal = goal - ball
  goal_dist = to_goal.norm(dim=-1)
  opp_pos = sim.pos[:, (1 - team) * P : (2 - team) * P] * sign
  opp_on = sim.on_field[:, (1 - team) * P : (2 - team) * P]
  opp_dist = (
    torch.where(opp_on, (opp_pos - ball[:, None]).norm(dim=-1), torch.inf)
    .min(-1)
    .values
  )
  shoot = goal_dist < 5.0 * sim.scale
  use_dribble = dribble & ~shoot & (opp_dist > 2.0)
  ang = torch.atan2(to_goal[:, 1], to_goal[:, 0])
  c_kind = torch.where(use_dribble, int(Intent.DRIBBLE), int(Intent.KICK))
  speed = torch.where(shoot, 0.8, -0.2)  # ~6.5 m/s shots, ~4 m/s long balls.
  speed = torch.where(use_dribble, 0.2, speed)  # ~0.9 m/s dribble.
  c_params = torch.stack([torch.cos(ang), torch.sin(ang), speed], -1)
  # Keeper as chaser: clear it upfield, away from the middle.
  # Keeper as chaser: clear it upfield, angled away from the goal mouth but
  # never towards the near touchline (a lone keeper plays as a field player).
  clear_ang = (-0.5 * ball[:, 1] / W).clamp(-0.5, 0.5)
  clear_ang = torch.where(
    ball[:, 1].abs() < 0.5 * W, 0.5 * torch.sign(ball[:, 1] + 1e-3), clear_ang
  )
  clear = torch.stack(
    [torch.cos(clear_ang), torch.sin(clear_ang), torch.zeros_like(ang)], -1
  )
  keeper_chases = (chaser == 0) & ~alone
  c_kind = torch.where(keeper_chases, int(Intent.KICK), c_kind)
  c_params = torch.where(keeper_chases[:, None], clear, c_params)
  m = is_chaser & playing[:, None]
  kind = torch.where(m, c_kind[:, None], kind)
  params = torch.where(m[..., None], c_params[:, None], params)
  return kind, params.clamp(-1, 1)
