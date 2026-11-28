"""Train the decision layer in the 2D team-soccer sim (PPO, curriculum).

One policy, shared by every robot of the learning team (team 0), each copy seeing
the match from its own robot (``TeamSoccerSim.observe``). Teammates and opponents
enter as sets (embedded, then mean- and max-pooled over the robots on the field),
so the same network plays 1v0 to 5v5 and uneven teams. The action is hybrid: an
intent (stop, move, dribble, kick) and its three numbers.

Curriculum (``policies/DECISION_LAYER_PLAN.md``, stages 1-4), each promoted on
the last 200 finished matches: 1v0 scoring; 1v1; 2v2 and 3v3; then mixed sizes
up to 5v5 including uneven teams, with kick-off starts. The opponent is the
scripted team (``mjlab.team_soccer.scripted``); self-play comes later.

Run with:
  uv run python scripts/team_soccer/train_decision.py [--envs 4096]
      [--iterations 20000] [--log-dir logs/team_soccer/decision]
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from mjlab.team_soccer import GameState, Intent, TeamSoccerSim
from mjlab.team_soccer.scripted import scripted_team
from mjlab.team_soccer.sim import NUM_INTENTS, NUM_PARAMS, SimConfig


@dataclass(frozen=True)
class Stage:
  name: str
  sizes: tuple[tuple[int, int], ...]
  kickoff: float  # Share of matches starting from a kick-off.
  match_seconds: float
  shaping: float  # Scale of the shaping rewards.
  promote_on: str | None  # "goals_for" or "score"; None: last stage.
  promote_at: float = 0.0


STAGES = (
  Stage("1v0", ((1, 0),), 0.0, 30.0, 1.0, "goals_for", 1.5),
  Stage("1v1", ((1, 1),), 0.0, 60.0, 0.7, "score", 0.65),
  Stage("2v2-3v3", ((2, 2), (3, 3)), 0.5, 120.0, 0.4, "score", 0.65),
  Stage(
    "mixed",
    ((3, 3), (4, 4), (5, 5), (5, 4), (4, 5), (3, 2), (2, 3)),
    0.5,
    120.0,
    0.2,
    None,
  ),
)


def _mlp(i: int, o: int, h: int = 128) -> nn.Sequential:
  return nn.Sequential(nn.Linear(i, h), nn.ELU(), nn.Linear(h, o), nn.ELU())


class SetEncoder(nn.Module):
  """Own features + pooled teammates + pooled opponents -> one vector."""

  def __init__(self, self_dim: int, ent_dim: int, width: int = 256) -> None:
    super().__init__()
    self.me = _mlp(self_dim, 128)
    self.mates = _mlp(ent_dim, 64, 64)
    self.opps = _mlp(ent_dim, 64, 64)
    self.trunk = nn.Sequential(
      nn.Linear(128 + 4 * 64, width), nn.ELU(), nn.Linear(width, width), nn.ELU()
    )

  @staticmethod
  def _pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask[..., None].float()
    mean = (x * m).sum(-2) / m.sum(-2).clamp_min(1.0)
    mx = torch.where(mask[..., None], x, -1e4).max(-2).values
    mx = torch.where(mask.any(-1, keepdim=True), mx, 0.0)
    return torch.cat([mean, mx], -1)

  def forward(self, o: dict[str, torch.Tensor]) -> torch.Tensor:
    return self.trunk(
      torch.cat(
        [
          self.me(o["self"]),
          self._pool(self.mates(o["mates"]), o["mates_mask"]),
          self._pool(self.opps(o["opps"]), o["opps_mask"]),
        ],
        -1,
      )
    )


class ActorCritic(nn.Module):
  def __init__(self, self_dim: int, ent_dim: int) -> None:
    super().__init__()
    self.actor_enc = SetEncoder(self_dim, ent_dim)
    self.critic_enc = SetEncoder(self_dim, ent_dim)
    self.logits = nn.Linear(256, NUM_INTENTS)
    self.mean = nn.Linear(256, NUM_PARAMS)
    self.log_std = nn.Parameter(torch.full((NUM_PARAMS,), -0.5))
    self.value = nn.Linear(256, 1)

  def dist(
    self, o: dict[str, torch.Tensor]
  ) -> tuple[torch.distributions.Categorical, torch.distributions.Normal]:
    h = self.actor_enc(o)
    cat = torch.distributions.Categorical(logits=self.logits(h))
    normal = torch.distributions.Normal(
      torch.tanh(self.mean(h)), self.log_std.exp().expand(h.shape[0], -1)
    )
    return cat, normal

  def v(self, o: dict[str, torch.Tensor]) -> torch.Tensor:
    return self.value(self.critic_enc(o))[..., 0]


def _log_prob(
  cat: torch.distributions.Categorical,
  normal: torch.distributions.Normal,
  kind: torch.Tensor,
  raw: torch.Tensor,
) -> torch.Tensor:
  """The numbers count only when the intent uses them (not STOP)."""
  lp = cat.log_prob(kind)
  return lp + normal.log_prob(raw).sum(-1) * (kind != Intent.STOP)


class Match:
  """The sim with team 0 learning, team 1 scripted, auto-reset by stage."""

  def __init__(self, num_envs: int, device: str) -> None:
    self.cfg = SimConfig(num_envs=num_envs, device=device)
    self.sim = TeamSoccerSim(self.cfg)
    self.device = device
    self.stage = STAGES[0]
    self.reset(torch.arange(num_envs, device=device))
    self.goals = torch.zeros(num_envs, 2, device=device)

  def reset(self, ids: torch.Tensor) -> None:
    st, n = self.stage, len(ids)
    if n == 0:
      return
    self.cfg.match_seconds = st.match_seconds
    sizes = torch.tensor(st.sizes, device=self.device)
    pick = sizes[torch.randint(0, len(st.sizes), (n,), device=self.device)]
    kickoff = torch.rand(n, device=self.device) < st.kickoff
    self.sim.reset(ids, n_players=pick, kickoff=kickoff)

  def obs(self) -> dict[str, torch.Tensor]:
    o = self.sim.observe(0)
    P = self.sim.P
    return {
      k: v.reshape(-1, *v.shape[2:]) if v.shape[1] == P else v for k, v in o.items()
    }

  def _team0_frame_ball(self) -> torch.Tensor:
    return self.sim.ball_pos[:, 0] / self.sim.half_len

  def _closest(self) -> torch.Tensor:
    s = self.sim
    d = (s.pos[:, : s.P] - s.ball_pos[:, None]).norm(dim=-1)
    return torch.where(s.able[:, : s.P], d, 1e3).min(-1).values.clamp(max=20.0)

  def step(
    self, kind: torch.Tensor, params: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """``kind`` [E, P], ``params`` [E, P, 3] for team 0. Returns the team
    reward [E], done [E] and finished-match stats."""
    s, sh = self.sim, self.stage.shaping
    k1, p1 = scripted_team(s, 1)
    was_live = s.ball_live.clone()
    bx0 = self._team0_frame_ball()
    d0 = self._closest()
    ev = s.step(torch.cat([kind, k1], 1), torch.cat([params, p1], 1))
    still_live = s.ball_live & was_live & (ev["goal"].abs().sum(-1) == 0)
    progress = torch.where(still_live, self._team0_frame_ball() - bx0, 0.0)
    approach = torch.where(still_live, d0 - self._closest(), 0.0)
    r = (
      10.0 * ev["goal"][:, 0]
      - 1.0 * ev["penalty"][:, 0]
      - 0.3 * ev["fall"][:, 0]
      + sh * (2.0 * progress + 0.5 * approach)
    )
    self.goals += ev["goal"].clamp_min(0)
    done = ev["done"]
    stats: dict[str, torch.Tensor] = {}
    if done.any():
      ids = done.nonzero()[:, 0]
      g = self.goals[ids]
      stats = {
        "goals_for": g[:, 0],
        "goals_against": g[:, 1],
        "score": (g[:, 0] > g[:, 1]).float() + 0.5 * (g[:, 0] == g[:, 1]).float(),
      }
      self.goals[ids] = 0
      self.reset(ids)
    return r, done, stats


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--envs", type=int, default=4096)
  ap.add_argument("--iterations", type=int, default=20_000)
  ap.add_argument("--steps", type=int, default=32)
  ap.add_argument("--epochs", type=int, default=4)
  ap.add_argument("--minibatches", type=int, default=8)
  ap.add_argument("--lr", type=float, default=3e-4)
  ap.add_argument("--gamma", type=float, default=0.99)
  ap.add_argument("--lam", type=float, default=0.95)
  ap.add_argument("--entropy", type=float, default=0.005)
  ap.add_argument("--save-interval", type=int, default=500)
  ap.add_argument("--log-dir", default="logs/team_soccer/decision")
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()
  dev = args.device
  log_dir = Path(args.log_dir) / time.strftime("%Y-%m-%d_%H-%M-%S")
  log_dir.mkdir(parents=True, exist_ok=True)

  env = Match(args.envs, dev)
  E, P = env.sim.E, env.sim.P
  o = env.obs()
  net = ActorCritic(o["self"].shape[-1], o["mates"].shape[-1]).to(dev)
  opt = torch.optim.Adam(net.parameters(), lr=args.lr)
  window: dict[str, deque[float]] = {
    k: deque(maxlen=200) for k in ("goals_for", "goals_against", "score")
  }
  stage_i = 0
  T = args.steps

  for it in range(args.iterations):
    t0 = time.time()
    buf: dict[str, list[torch.Tensor]] = {
      k: [] for k in ("kind", "raw", "logp", "value", "reward", "done", "actor")
    }
    obs_buf: list[dict[str, torch.Tensor]] = []
    with torch.no_grad():
      for _ in range(T):
        o = env.obs()
        cat, normal = net.dist(o)
        kind = cat.sample()
        raw = normal.sample()
        buf["logp"].append(_log_prob(cat, normal, kind, raw))
        buf["value"].append(net.v(o))
        buf["kind"].append(kind)
        buf["raw"].append(raw)
        buf["actor"].append(o["actor"].reshape(-1))
        obs_buf.append(o)
        r, done, stats = env.step(kind.view(E, P), raw.view(E, P, -1))
        buf["reward"].append(r.repeat_interleave(P))
        buf["done"].append(done.repeat_interleave(P).float())
        for k, v in stats.items():
          window[k].extend(v.tolist())
      last_v = net.v(env.obs())
    # GAE over the team reward, per robot slot.
    rew = torch.stack(buf["reward"])
    don = torch.stack(buf["done"])
    val = torch.stack(buf["value"])
    adv = torch.zeros_like(rew)
    gae = torch.zeros_like(last_v)
    for t in reversed(range(T)):
      nv = last_v if t == T - 1 else val[t + 1]
      delta = rew[t] + args.gamma * nv * (1 - don[t]) - val[t]
      gae = delta + args.gamma * args.lam * (1 - don[t]) * gae
      adv[t] = gae
    ret = adv + val
    mask = torch.stack(buf["actor"])
    flat = {k: torch.cat([ob[k] for ob in obs_buf]) for k in obs_buf[0]}
    kind_all = torch.cat(buf["kind"])
    raw_all = torch.cat(buf["raw"])
    logp_old = torch.cat(buf["logp"])
    adv_all, ret_all, m_all = adv.reshape(-1), ret.reshape(-1), mask.reshape(-1)
    sel = m_all.nonzero()[:, 0]
    a_sel = adv_all[sel]
    adv_all[sel] = (a_sel - a_sel.mean()) / (a_sel.std() + 1e-8)
    n = len(sel)
    mb = max(1, n // args.minibatches)
    for _ in range(args.epochs):
      perm = sel[torch.randperm(n, device=dev)]
      for i in range(0, n, mb):
        idx = perm[i : i + mb]
        ob = {k: v[idx] for k, v in flat.items()}
        cat, normal = net.dist(ob)
        lp = _log_prob(cat, normal, kind_all[idx], raw_all[idx])
        ratio = (lp - logp_old[idx]).exp()
        a = adv_all[idx]
        pg = -torch.min(ratio * a, ratio.clamp(0.8, 1.2) * a).mean()
        vl = (net.v(ob) - ret_all[idx]).square().mean()
        ent = cat.entropy().mean() + 0.1 * normal.entropy().sum(-1).mean()
        loss = pg + 0.5 * vl - args.entropy * ent
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

    stage = env.stage
    have = len(window["score"]) >= 200
    if have and stage.promote_on is not None:
      metric = sum(window[stage.promote_on]) / len(window[stage.promote_on])
      if metric >= stage.promote_at and stage_i + 1 < len(STAGES):
        stage_i += 1
        env.stage = STAGES[stage_i]
        env.reset(torch.arange(E, device=dev))
        env.goals.zero_()
        for w in window.values():
          w.clear()
        print(f"[decision] it {it}: promoted to stage {env.stage.name}", flush=True)
    if it % 10 == 0:

      def avg(k: str) -> float:
        return sum(window[k]) / max(1, len(window[k]))

      playing = (env.sim.state == GameState.PLAYING).float().mean().item()
      print(
        f"[decision] it {it} stage {env.stage.name} | matches {len(window['score'])}"
        f" goals for {avg('goals_for'):.2f} against {avg('goals_against'):.2f}"
        f" score {avg('score'):.2f} | reward/step {rew.mean():.3f} value loss "
        f"{vl.item():.3f} std {net.log_std.exp().mean():.2f} | playing "
        f"{playing:.0%} | {time.time() - t0:.1f}s",
        flush=True,
      )
    if (it + 1) % args.save_interval == 0 or it == args.iterations - 1:
      torch.save(
        {
          "net": net.state_dict(),
          "opt": opt.state_dict(),
          "iteration": it,
          "stage": env.stage.name,
          "args": vars(args),
        },
        log_dir / f"decision_{it}.pt",
      )


if __name__ == "__main__":
  main()
