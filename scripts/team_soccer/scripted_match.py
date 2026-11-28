"""Scripted team against scripted team in the 2D sim: a smoke test and baseline.

Plays full matches (kick-off start) at several team sizes and prints goals,
set plays, penalties and falls per match, and the simulator's speed.

Run with:
  uv run python scripts/team_soccer/scripted_match.py [num_envs] [device]
"""

import sys
import time

import torch

from mjlab.team_soccer import GameState, Penalty, SetPlay, TeamSoccerSim
from mjlab.team_soccer.scripted import scripted_team
from mjlab.team_soccer.sim import SimConfig


def main() -> None:
  num_envs = int(sys.argv[1]) if len(sys.argv) > 1 else 512
  device = sys.argv[2] if len(sys.argv) > 2 else "cuda:0"
  for sizes in ((3, 3), (5, 5), (5, 4), (1, 1)):
    sim = TeamSoccerSim(SimConfig(num_envs=num_envs, device=device))
    ids = torch.arange(num_envs, device=device)
    n = torch.tensor(sizes, device=device).expand(num_envs, 2)
    sim.reset(ids, n_players=n, kickoff=True)
    goals = torch.zeros(num_envs, 2, device=device)
    pens = torch.zeros(num_envs, 2, device=device)
    falls = torch.zeros(num_envs, 2, device=device)
    set_plays = torch.zeros(len(SetPlay), device=device)
    prev_stopped = sim.stopped > 0
    steps = 0
    t0 = time.time()
    while not sim.done.all():
      k0, p0 = scripted_team(sim, 0)
      k1, p1 = scripted_team(sim, 1)
      ev = sim.step(torch.cat([k0, k1], 1), torch.cat([p0, p1], 1))
      run = ~ev["done"]
      goals += ev["goal"].clamp_min(0) * run[:, None]
      pens += ev["penalty"] * run[:, None]
      falls += ev["fall"] * run[:, None]
      new_sp = (sim.stopped > 0) & ~prev_stopped
      set_plays += torch.bincount(sim.set_play[new_sp], minlength=len(SetPlay))
      prev_stopped = sim.stopped > 0
      steps += 1
      assert torch.isfinite(sim.pos).all() and torch.isfinite(sim.ball_pos).all()
    dt = time.time() - t0
    secs = sim.cfg.match_seconds
    sps = steps * num_envs / dt
    print(
      f"RESULT {sizes[0]}v{sizes[1]} ({num_envs} matches of {secs:.0f} s): "
      f"goals {goals.sum(-1).mean():.2f}/match (team0 {goals[:, 0].mean():.2f}, "
      f"team1 {goals[:, 1].mean():.2f}); penalties {pens.sum(-1).mean():.2f}; "
      f"falls {falls.sum(-1).mean():.2f}; finished "
      f"{(sim.state == GameState.FINISHED).float().mean():.0%}"
    )
    names = [s.name for s in SetPlay]
    print(
      "RESULT   set plays per match: "
      + ", ".join(
        f"{names[i]} {set_plays[i] / num_envs:.2f}"
        for i in range(1, len(SetPlay))
        if set_plays[i] > 0
      )
    )
    pc = sim.penalty_counts / num_envs
    print(
      "RESULT   penalties per match: "
      + ", ".join(
        f"{Penalty(i).name} {pc[i]:.2f}" for i in range(1, len(Penalty)) if pc[i] > 0
      )
    )
    print(
      f"RESULT   speed {sps:,.0f} decisions/s ({sps * 0.2 / 3600:.1f} "
      "match-hours per second)"
    )


if __name__ == "__main__":
  main()
