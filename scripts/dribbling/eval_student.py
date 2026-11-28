"""Student vs expert, skill by skill, on each skill's play environment.

For every skill the expert drives the environment for ``STEPS`` steps, then the
student does (with that skill's one-hot), from a fresh reset. Reports the mean
reward per step (the skill's own training reward, so it scores how well each
does that skill's task), how many of the episodes that ended were falls, and
the student's median per-step RMS distance from the expert's joint targets on
the states the student visits (median: a few steps of a falling robot would
swamp a mean).

Run with:
  uv run python scripts/dribbling/eval_student.py <student_N.pt> \
    [num_envs] [play|train]
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from train_student import SkillWorld, _ensure_expert_flags, _fell  # noqa: E402

from mjlab.tasks.dribbling.student import SKILLS, StudentPolicy  # noqa: E402

STEPS = 1500


def _run(world: SkillWorld, act, scale: torch.Tensor) -> tuple[float, int, int, float]:
  """Mean reward per step, falls, episodes ended, median per-step RMS error."""
  obs, _ = world.env.reset()
  reward = 0.0
  falls = ends = 0
  errs = []
  with torch.no_grad():
    for _ in range(STEPS):
      target = world.expert(obs)
      action = act(obs, target)
      errs.append(((action - target) * scale).square().mean(-1).sqrt())
      obs, rew, dones, _ = world.env.step(action)
      reward += rew.mean().item()
      done = dones.bool()
      ends += int(done.sum())
      falls += int((_fell(world.base) & done).sum())
  return reward / STEPS, falls, ends, torch.cat(errs).median().item()


def main() -> None:
  _ensure_expert_flags()
  ckpt_path = sys.argv[1]
  num_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 512
  play = (sys.argv[3] if len(sys.argv) > 3 else "play") == "play"
  dev = "cuda:0"
  ckpt = torch.load(ckpt_path, map_location=dev)
  names = [s["name"] for s in ckpt["skills"]]
  assert names == [s.name for s in SKILLS], f"skill order changed: {names}"
  student = StudentPolicy().to(dev)
  student.load_state_dict(ckpt["student"])
  student.eval()
  print(f"RESULT {ckpt_path} (iteration {ckpt['iteration']})")
  print(
    f"RESULT {'play' if play else 'train'} config, {num_envs} envs x {STEPS} steps\n"
    "RESULT skill            | reward/step expert -> student | falls/episodes "
    "ended expert -> student | student median rmse"
  )
  for i in range(len(SKILLS)):
    world = SkillWorld(i, num_envs, dev, play=play)
    scale = world.action_scale()
    clip = world.clip or float("inf")
    e_rew, e_falls, e_ends, _ = _run(world, lambda o, t, c=clip: t.clamp(-c, c), scale)
    s_rew, s_falls, s_ends, rmse = _run(
      world, lambda o, t, w=world: student(o["actor"], w.onehot), scale
    )
    print(
      f"RESULT {world.name:16s} | {e_rew:7.3f} -> {s_rew:7.3f} "
      f"({s_rew / e_rew:5.0%}) | {e_falls}/{e_ends} -> {s_falls}/{s_ends} | "
      f"{rmse:.3f} rad",
      flush=True,
    )
    world.env.close()


if __name__ == "__main__":
  main()
