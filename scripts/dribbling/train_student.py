"""Distil the six K1 ball-skill experts into one student policy with DAgger.

Every skill's training environment runs in this one process, with the flags
its expert was trained with (``EXPERT_ENV_FLAGS``) and every curriculum at its
final stage. Each step the student acts (the expert instead, with a probability
that decays from 1 to 0 over ``--beta-iters`` iterations), and the expert of
that environment's skill labels the state with its mean action. The labels go
into a FIFO buffer, and the student is fitted to them by mean squared error on
the joint targets, ``scale * (a_student - a_expert)``, in radians.

The handover state banks that the experts were fine-tuned from are part of
their training environments, so the student also learns the states one skill
hands to the next.

Logged per skill: the loss, the environment's episode return and the share of
episodes that ended in a fall. Once beta reaches 0 the return is the student's
own; compare it with the first iterations (the experts driving).

Run with:
  uv run python scripts/dribbling/train_student.py [--iterations 3000] ...
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.student import (
  EXPERT_ENV_FLAGS,
  NUM_ACTIONS,
  OBS_DIM,
  SKILLS,
  StudentPolicy,
)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

# Far past the last curriculum stage of every task.
FINAL_CURRICULUM_STEP = 10**9


def _ensure_expert_flags() -> None:
  """Re-run this script with the experts' flags if they are not all set.

  ``mjlab.tasks`` reads them on import, so setting them now would be too late.
  """
  wrong = {k: v for k, v in EXPERT_ENV_FLAGS.items() if os.environ.get(k) != v}
  if not wrong:
    return
  if os.environ.get("_MJLAB_STUDENT_REEXEC") == "1":
    raise RuntimeError(f"expert flags still not set after re-exec: {wrong}")
  env = {**os.environ, **EXPERT_ENV_FLAGS, "_MJLAB_STUDENT_REEXEC": "1"}
  print(f"[student] re-running with the experts' flags: {sorted(wrong)}", flush=True)
  os.execvpe(sys.executable, [sys.executable, *sys.argv], env)


class SkillWorld:
  """One skill's training environment and its frozen expert."""

  def __init__(
    self, index: int, num_envs: int, device: str, play: bool = False
  ) -> None:
    skill = SKILLS[index]
    self.index = index
    self.name = skill.name
    cfg = load_env_cfg(skill.task_id, play=play)
    cfg.scene.num_envs = num_envs
    agent_cfg = load_rl_cfg(skill.task_id)
    self.clip = agent_cfg.clip_actions
    self.base = ManagerBasedRlEnv(cfg=cfg, device=device)
    self.env = RslRlVecEnvWrapper(self.base, clip_actions=self.clip)
    runner_cls = load_runner_cls(skill.task_id)
    assert runner_cls is not None
    runner = runner_cls(self.env, asdict(agent_cfg), device=device)
    runner.load(
      skill.checkpoint, load_cfg={"actor": True}, strict=True, map_location=device
    )
    self.expert = runner.get_inference_policy(device=device)
    self.base.common_step_counter = FINAL_CURRICULUM_STEP
    self.obs, _ = self.env.reset()
    actor_dim = self.obs["actor"].shape[-1]
    assert actor_dim == OBS_DIM, f"{self.name}: actor obs {actor_dim} != {OBS_DIM}"
    assert self.env.num_actions == NUM_ACTIONS
    self.onehot = torch.zeros(num_envs, len(SKILLS), device=device)
    self.onehot[:, index] = 1.0
    self.ret = torch.zeros(num_envs, device=device)
    self.finished_returns: list[torch.Tensor] = []
    self.finished_falls: list[torch.Tensor] = []

  def action_scale(self) -> torch.Tensor:
    term = self.base.action_manager.get_term("joint_pos")
    assert isinstance(term, JointPositionAction)
    scale = term._scale  # noqa: SLF001
    if isinstance(scale, torch.Tensor):
      return scale[0].clone()
    return torch.full((NUM_ACTIONS,), float(scale), device=self.base.device)

  def drain_stats(self) -> tuple[float, float, int]:
    if not self.finished_returns:
      return float("nan"), float("nan"), 0
    returns = torch.cat(self.finished_returns)
    falls = torch.cat(self.finished_falls)
    self.finished_returns.clear()
    self.finished_falls.clear()
    return returns.mean().item(), falls.float().mean().item(), returns.numel()


class LabelBuffer:
  """FIFO of (observation, skill, episode step, expert action) on the GPU."""

  def __init__(self, capacity: int, device: str) -> None:
    self.obs = torch.zeros(capacity, OBS_DIM, device=device)
    self.skill = torch.zeros(capacity, dtype=torch.long, device=device)
    self.step = torch.zeros(capacity, dtype=torch.long, device=device)
    self.target = torch.zeros(capacity, NUM_ACTIONS, device=device)
    self.capacity = capacity
    self.next = 0
    self.size = 0

  def add(
    self, obs: torch.Tensor, skill: int, step: torch.Tensor, target: torch.Tensor
  ) -> None:
    n = obs.shape[0]
    idx = (self.next + torch.arange(n, device=obs.device)) % self.capacity
    self.obs[idx] = obs
    self.skill[idx] = skill
    self.step[idx] = step
    self.target[idx] = target
    self.next = (self.next + n) % self.capacity
    self.size = min(self.size + n, self.capacity)

  def sample(
    self, n: int
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = torch.randint(self.size, (n,), device=self.obs.device)
    return self.obs[idx], self.skill[idx], self.step[idx], self.target[idx]


def _fell(base: ManagerBasedRlEnv) -> torch.Tensor:
  """Per env: did the episode that just ended end in a fall (not a timeout)?"""
  tm = base.termination_manager
  fell = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
  for name in tm.active_terms:
    if name in ("fell_over", "base_too_low", "bad_orientation"):
      fell |= tm.get_term(name).bool()
  return fell


def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--envs-per-skill", type=int, default=1024)
  p.add_argument("--iterations", type=int, default=3000)
  p.add_argument("--steps-per-iter", type=int, default=24)
  p.add_argument("--beta-iters", type=int, default=300)
  p.add_argument("--buffer", type=int, default=1_500_000)
  p.add_argument("--updates-per-iter", type=int, default=8)
  p.add_argument("--batch", type=int, default=32_768)
  p.add_argument("--lr", type=float, default=5e-4)
  p.add_argument(
    "--lr-final",
    type=float,
    default=None,
    help="Learning rate at the last iteration, reached linearly (default: --lr).",
  )
  p.add_argument(
    "--early-weight",
    type=float,
    default=0.0,
    help="Extra loss weight on the first --early-steps steps of an episode: the "
    "reset and hand-over starts, where the student's error and falls concentrate.",
  )
  p.add_argument("--early-steps", type=int, default=100)
  p.add_argument("--normalizer-iters", type=int, default=200)
  p.add_argument("--save-interval", type=int, default=250)
  p.add_argument("--resume", type=str, default="")
  p.add_argument("--log-dir", type=str, default="")
  p.add_argument("--device", type=str, default="cuda:0")
  return p.parse_args()


def main() -> None:
  _ensure_expert_flags()
  args = parse_args()
  dev = args.device
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  log_dir = Path(args.log_dir or f"logs/student/k1_ball_skills/{stamp}")
  log_dir.mkdir(parents=True, exist_ok=True)
  writer = SummaryWriter(str(log_dir))
  print(f"[student] logging to {log_dir}", flush=True)

  worlds = [SkillWorld(i, args.envs_per_skill, dev) for i in range(len(SKILLS))]
  scale = worlds[0].action_scale()
  for w in worlds[1:]:
    assert torch.allclose(w.action_scale(), scale), f"{w.name}: action scales differ"
  clip = worlds[0].clip

  student = StudentPolicy().to(dev)
  opt = torch.optim.Adam(student.mlp.parameters(), lr=args.lr)
  start_iter = 0
  if args.resume:
    ckpt = torch.load(args.resume, map_location=dev)
    student.load_state_dict(ckpt["student"])
    opt.load_state_dict(ckpt["optimizer"])
    start_iter = ckpt["iteration"] + 1
    print(f"[student] resumed from {args.resume} at iteration {start_iter}")
  buffer = LabelBuffer(args.buffer, dev)

  def save(it: int) -> None:
    path = log_dir / f"student_{it}.pt"
    torch.save(
      {
        "student": student.state_dict(),
        "optimizer": opt.state_dict(),
        "iteration": it,
        "skills": [asdict(s) for s in SKILLS],
        "expert_env_flags": EXPERT_ENV_FLAGS,
        "args": vars(args),
      },
      path,
    )
    print(f"[student] saved {path}", flush=True)

  for it in range(start_iter, args.iterations):
    t0 = time.time()
    beta = max(0.0, 1.0 - it / max(args.beta_iters, 1))
    if args.lr_final is not None:
      frac = it / max(args.iterations - 1, 1)
      for group in opt.param_groups:
        group["lr"] = args.lr + (args.lr_final - args.lr) * frac
    fit_norm = it < args.normalizer_iters
    student.normalizer.train(fit_norm)
    student.mlp.eval()
    with torch.no_grad():
      for _ in range(args.steps_per_iter):
        for w in worlds:
          obs = w.obs["actor"]
          assert isinstance(obs, torch.Tensor)
          target = w.expert(w.obs)
          if clip is not None:
            target = target.clamp(-clip, clip)
          if fit_norm:
            student.normalizer.update(obs)
          own = student(obs, w.onehot)
          use_expert = torch.rand(obs.shape[0], 1, device=dev) < beta
          action = torch.where(use_expert, target, own)
          buffer.add(obs, w.index, w.base.episode_length_buf, target)
          w.obs, rew, dones, _ = w.env.step(action)
          w.ret += rew
          done = dones.bool()
          if done.any():
            w.finished_returns.append(w.ret[done].clone())
            w.finished_falls.append(_fell(w.base)[done])
            w.ret[done] = 0.0
    t_collect = time.time() - t0

    student.mlp.train()
    per_skill_loss = torch.zeros(len(SKILLS), device=dev)
    per_skill_n = torch.zeros(len(SKILLS), device=dev)
    total = 0.0
    for _ in range(args.updates_per_iter):
      obs, skill, step, target = buffer.sample(args.batch)
      onehot = torch.nn.functional.one_hot(skill, len(SKILLS)).float()
      err = ((student(obs, onehot) - target) * scale).square().mean(dim=-1)
      weight = 1.0 + args.early_weight * (step < args.early_steps).float()
      loss = (weight * err).sum() / weight.sum()
      opt.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(student.mlp.parameters(), 1.0)
      opt.step()
      total += loss.item()
      per_skill_loss.index_add_(0, skill, err.detach())
      per_skill_n.index_add_(0, skill, torch.ones_like(err))
    per_skill_loss /= per_skill_n.clamp(min=1)
    t_total = time.time() - t0

    writer.add_scalar("loss/total", total / args.updates_per_iter, it)
    writer.add_scalar("dagger/beta", beta, it)
    writer.add_scalar("dagger/lr", opt.param_groups[0]["lr"], it)
    for w in worlds:
      writer.add_scalar(f"loss/{w.name}", per_skill_loss[w.index].item(), it)
    # Episode stats are pooled over each print window and weighted by episode:
    # every environment starts together, so time-outs arrive in bursts, and a
    # per-iteration average over-weights the iterations where only falls ended.
    if it % 10 == 0 or it == args.iterations - 1:
      lines = []
      for w in worlds:
        ret, fall, n = w.drain_stats()
        sl = per_skill_loss[w.index].item()
        if n:
          writer.add_scalar(f"return/{w.name}", ret, it)
          writer.add_scalar(f"fall_rate/{w.name}", fall, it)
        lines.append(
          f"  {w.name:16s} rmse {sl**0.5:.3f} rad | return {ret:8.2f} | "
          f"fell {fall:5.1%} of {n}"
        )
      print(
        f"[student] it {it} beta {beta:.2f} loss {total / args.updates_per_iter:.4f}"
        f" | collect {t_collect:.1f}s total {t_total:.1f}s",
        flush=True,
      )
      print("\n".join(lines), flush=True)
    if (it + 1) % args.save_interval == 0 or it == args.iterations - 1:
      save(it)

  writer.close()
  for w in worlds:
    w.env.close()


if __name__ == "__main__":
  main()
