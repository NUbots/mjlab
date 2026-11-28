"""Receive -> dribble through cones -> shoot, with the one student policy.

The course, operator and scoring of ``demo_receive_dribble_shoot.py``, but each
phase runs the distilled student with that skill's one-hot instead of a
separate expert, so the action history stays one network's across every
switch. Run the expert version on the same course to compare:

  uv run python scripts/dribbling/demo_receive_dribble_shoot.py \\
      <receive.pt> <dribble.pt> <kick.pt> --headless 40

Run with:
  uv run python scripts/dribbling/demo_student_chain.py <student_N.pt> \\
      [--headless N]
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from demo_receive_dribble_shoot import Operator, make_env, run_headless  # noqa: E402

from mjlab.tasks.dribbling.student import SKILLS, StudentPolicy  # noqa: E402
from mjlab.viewer import NativeMujocoViewer  # noqa: E402

# Operator phase -> student skill.
PHASE_SKILLS = {"receive": "receive", "dribble": "dribble", "kick": "kick"}


def main() -> None:
  args = sys.argv[1:]
  headless = 0
  if "--headless" in args:
    i = args.index("--headless")
    headless = int(args[i + 1])
    del args[i : i + 2]
  device = "cuda:0"
  ckpt = torch.load(args[0], map_location=device)
  names = [s["name"] for s in ckpt["skills"]]
  assert names == [s.name for s in SKILLS], f"skill order changed: {names}"
  student = StudentPolicy().to(device)
  student.load_state_dict(ckpt["student"])
  student.eval()

  base, env = make_env(device)

  def as_policy(skill: str):
    onehot = torch.zeros(1, len(SKILLS), device=device)
    onehot[0, names.index(skill)] = 1.0
    return lambda obs: student(obs["actor"], onehot)

  policies = {phase: as_policy(skill) for phase, skill in PHASE_SKILLS.items()}
  operator = Operator(base, policies, verbose=not headless)
  if headless:
    run_headless(base, env, operator, headless)
    env.close()
    return
  NativeMujocoViewer(env, operator).run()


if __name__ == "__main__":
  main()
