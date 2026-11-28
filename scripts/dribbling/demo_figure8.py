"""Dribble a figure of eight that shrinks every lap, and measure where it breaks.

The figure is two circles of radius R touching at the start point. The
dribble policy is steered round the upper circle anticlockwise, then the lower
one clockwise, by pointing its ball-velocity command at a point a short way
ahead on the circle. After each full figure R drops to the next value in
``RADII``. For every circle the script records how closely the ball followed
it and whether it got round; a circle is lost when the ball strays from the
line, gets away from the robot, the robot falls, or it stalls.

Run with:
  uv run python scripts/dribbling/demo_figure8.py <dribble.pt> [--headless N]

``--headless N`` runs N robots at once without a window and prints a table.
"""

import math
import os
import sys
from dataclasses import asdict

import mujoco
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp import BallVelocityCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.viewer import NativeMujocoViewer, ViewerConfig

TASK = "Mjlab-Dribble-Flat-Booster-K1"
RADII = (2.0, 1.5, 1.2, 1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2)
# NUSim's DribbleBench protocol: FIG8_RADII=0.8 (one radius per run) and
# FIG8_HOLD_S=1.6, the ball held still that long before the figure starts from
# wherever the ball then is.
if os.environ.get("FIG8_RADII"):
  RADII = tuple(float(r) for r in os.environ["FIG8_RADII"].split(","))
HOLD_S = float(os.environ.get("FIG8_HOLD_S", "0"))
SPEED = 0.6  # Commanded ball speed, m/s.
BALL_START = 0.5  # Ball this far ahead of the robot at the start.
CIRCLE_TIMEOUT_S = 90.0


def _lost_margin(radius: float) -> float:
  """Radial error (m) beyond which the ball has left the circle."""
  return 0.15 + 0.5 * radius


def _add_path(spec: mujoco.MjSpec) -> None:
  """Dots along every figure of eight: blue for the widest, red the tightest."""
  world = spec.worldbody
  for k, radius in enumerate(RADII):
    mix = k / (len(RADII) - 1)
    dots = max(10, int(2 * math.pi * radius / 0.25))
    for side in (1.0, -1.0):
      for j in range(dots):
        angle = 2 * math.pi * j / dots
        world.add_geom(
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=(0.015, 0.002, 0.0),
          pos=(
            BALL_START + radius * math.cos(angle),
            side * radius + radius * math.sin(angle),
            0.003,
          ),
          rgba=(mix, 0.3, 1.0 - mix, 1.0),
          contype=0,
          conaffinity=0,
        )


class FigureEight:
  """Steers every environment round the shrinking figure and keeps score."""

  def __init__(self, base: ManagerBasedRlEnv, policy, restart: bool):
    self.base, self.policy, self.restart = base, policy, restart
    self.term = base.command_manager.get_term("ball_velocity")
    assert isinstance(self.term, BallVelocityCommand)
    self.robot, self.ball = base.scene["robot"], base.scene["ball"]
    n, dev = base.num_envs, base.device
    self.n, self.dev = n, dev
    self.radii = torch.tensor(RADII, device=dev)
    self.start = base.scene.env_origins[:, :2] + torch.tensor(
      [BALL_START, 0.0], device=dev
    )
    shape = (n, len(RADII), 2)
    self.completed = torch.zeros(shape, dtype=torch.bool, device=dev)
    self.attempted = torch.zeros(shape, dtype=torch.bool, device=dev)
    self.err_sum = torch.zeros(shape, device=dev)
    self.err_max = torch.zeros(shape, device=dev)
    self.ball_radius_sum = torch.zeros(shape, device=dev)
    self.robot_radius_sum = torch.zeros(shape, device=dev)
    self.steps = torch.zeros(shape, device=dev)
    self.reason = [""] * n
    self._begin(torch.arange(n, device=dev))
    self.finished = torch.zeros(n, dtype=torch.bool, device=dev)
    self.hold_steps = int(HOLD_S / base.step_dt)

  def _begin(self, ids: torch.Tensor) -> None:
    if not hasattr(self, "level"):
      self.level = torch.zeros(self.n, dtype=torch.long, device=self.dev)
      self.side = torch.zeros(self.n, dtype=torch.long, device=self.dev)
      self.swept = torch.zeros(self.n, device=self.dev)
      self.prev_angle = torch.zeros(self.n, device=self.dev)
      self.fresh = torch.ones(self.n, dtype=torch.bool, device=self.dev)
      self.calls = torch.zeros(self.n, dtype=torch.long, device=self.dev)
    self.calls[ids] = 0
    self.level[ids] = 0
    self.side[ids] = 0
    self.swept[ids] = 0.0
    self.fresh[ids] = True

  def _lose(self, mask: torch.Tensor, why: str) -> None:
    for i in mask.nonzero().flatten().tolist():
      radius = RADII[int(self.level[i])]
      which = "upper" if int(self.side[i]) == 0 else "lower"
      self.reason[i] = f"{why} on the {radius} m {which} circle"
      if self.n <= 8:
        b = (self.ball.data.root_link_pos_w[i, :2] - self.start[i]).tolist()
        print(
          f"[fig8] env {i}: {self.reason[i]}; ball at ({b[0]:.2f}, {b[1]:.2f}) "
          f"from the start, swept {math.degrees(self.swept[i].item()):.0f} deg",
          flush=True,
        )
      if self.n == 1:
        print(f"[fig8] LOST: {self.reason[i]}", flush=True)
    self.finished |= mask

  def __call__(self, obs) -> torch.Tensor:
    base = self.base
    rows = torch.arange(self.n, device=self.dev)
    # An environment that reset itself (a fall) has lost its circle.
    self.calls += 1
    reset = (base.episode_length_buf <= 1) & (self.calls > 5) & ~self.finished
    if reset.any():
      self._lose(reset, "fell")
    if self.restart and self.finished.any():
      # Put the robot and ball back at the start before trying again.
      ids = self.finished.nonzero().flatten()
      base._reset_idx(ids)
      self._begin(ids)
      self.finished[ids] = False
      return torch.zeros(self.n, base.action_manager.total_action_dim, device=self.dev)
    holding = self.calls <= self.hold_steps
    if holding.any():
      ball_now = self.ball.data.root_link_pos_w[:, :2]
      self.start = torch.where(holding.unsqueeze(-1), ball_now, self.start)
      self.fresh |= holding
    active = ~self.finished & ~holding

    radius = self.radii[self.level]
    sign = torch.where(self.side == 0, 1.0, -1.0)  # Upper CCW, lower CW.
    centre = self.start + torch.stack([torch.zeros_like(radius), sign * radius], -1)
    ball = self.ball.data.root_link_pos_w[:, :2]
    robot = self.robot.data.root_link_pos_w[:, :2]
    rel = ball - centre
    dist = torch.norm(rel, dim=-1)
    angle = torch.atan2(rel[:, 1], rel[:, 0])
    start_angle = -sign * math.pi / 2
    self.prev_angle = torch.where(self.fresh, start_angle, self.prev_angle)
    delta = torch.atan2(
      torch.sin(angle - self.prev_angle), torch.cos(angle - self.prev_angle)
    )
    self.swept += torch.where(active & ~self.fresh, sign * delta, 0.0)
    self.prev_angle = angle
    self.fresh &= False

    idx = (rows, self.level, self.side)
    err = (dist - radius).abs()
    live = active.float()
    self.attempted[idx] |= active
    self.err_sum[idx] += live * err
    self.err_max[idx] = torch.maximum(self.err_max[idx], live * err)
    self.ball_radius_sum[idx] += live * dist
    self.robot_radius_sum[idx] += live * torch.norm(robot - centre, dim=-1)
    self.steps[idx] += live

    margin = 0.15 + 0.5 * radius
    self._lose(active & (err > margin), "ball left the line")
    self._lose(active & (torch.norm(ball - robot, dim=-1) > 1.0), "ball got away")
    timeout = self.steps[idx] * base.step_dt > CIRCLE_TIMEOUT_S
    self._lose(active & ~self.finished & timeout, "stalled")
    active = ~self.finished & ~holding

    done = active & (self.swept >= 2 * math.pi)
    if done.any():
      self.completed[rows[done], self.level[done], self.side[done]] = True
      if self.n == 1:
        r = RADII[int(self.level[0])]
        which = "upper" if int(self.side[0]) == 0 else "lower"
        k = (0, int(self.level[0]), int(self.side[0]))
        print(
          f"[fig8] {r} m {which} circle done in "
          f"{self.steps[k].item() * base.step_dt:.0f} s; ball stayed within "
          f"{self.err_max[k].item():.2f} m of the line (mean "
          f"{(self.err_sum[k] / self.steps[k]).item():.2f} m)",
          flush=True,
        )
      next_level = done & (self.side == 1)
      self.side = torch.where(done, 1 - self.side, self.side)
      self.level = torch.where(next_level, self.level + 1, self.level)
      self.swept = torch.where(done, torch.zeros_like(self.swept), self.swept)
      self.fresh |= done
      all_done = self.level >= len(RADII)
      if all_done.any():
        for i in all_done.nonzero().flatten().tolist():
          self.reason[i] = "completed every circle"
        self.finished |= all_done
        self.level = self.level.clamp(max=len(RADII) - 1)

    # Aim at a point a short arc ahead on the current circle.
    radius = self.radii[self.level]
    sign = torch.where(self.side == 0, 1.0, -1.0)
    centre = self.start + torch.stack([torch.zeros_like(radius), sign * radius], -1)
    rel = ball - centre
    angle = torch.atan2(rel[:, 1], rel[:, 0])
    lookahead = (0.5 * radius).clamp(0.1, 0.5)
    ahead = angle + sign * lookahead / radius
    target = centre + radius.unsqueeze(-1) * torch.stack(
      [torch.cos(ahead), torch.sin(ahead)], -1
    )
    to_target = target - ball
    command = (
      SPEED * to_target / torch.norm(to_target, dim=-1, keepdim=True).clamp(min=1e-6)
    )
    command = torch.where((self.finished | holding).unsqueeze(-1), 0.0, command)
    self.term.vel_command_w[:, :2] = command
    return self.policy(obs)


def main() -> None:
  args = sys.argv[1:]
  headless = 0
  if "--headless" in args:
    i = args.index("--headless")
    headless = int(args[i + 1])
    del args[i : i + 2]
  ckpt = args[0]

  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = headless or 1
  cfg.curriculum = {}
  cfg.episode_length_s = 3600.0
  cfg.events.pop("push_robot", None)
  cfg.terminations.pop("ball_out_of_reach", None)
  reset = cfg.events["reset_robot_and_ball"].params
  reset["robot_xy_range"] = (0.0, 0.0)
  reset["robot_yaw_range"] = (0.0, 0.0)
  reset["ball_distance_range"] = (BALL_START, BALL_START)
  reset["ball_bearing_range"] = (0.0, 0.0)
  cfg.commands["ball_velocity"].resampling_time_range = (1.0e6, 1.0e6)
  cfg.commands["ball_velocity"].rel_standing_envs = 0.0
  if not headless:
    original = cfg.scene.spec_fn

    def spec_fn(spec: mujoco.MjSpec) -> None:
      if original is not None:
        original(spec)
      _add_path(spec)

    cfg.scene.spec_fn = spec_fn
    cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
    cfg.viewer.lookat = (BALL_START, 0.0, 0.0)
    cfg.viewer.distance = 9.0
    cfg.viewer.elevation = -60.0
    cfg.viewer.azimuth = 90.0

  agent_cfg = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  pilot = FigureEight(base, policy, restart=not headless)

  if not headless:
    print(f"[fig8] radii {RADII} m, commanded ball speed {SPEED} m/s", flush=True)
    NativeMujocoViewer(env, pilot).run()
    return

  obs, _ = env.reset()
  with torch.no_grad():
    while not bool(pilot.finished.all()):
      obs, _, _, _ = env.step(pilot(obs))
  dt = base.step_dt
  print(f"RESULT {headless} robots, commanded ball speed {SPEED} m/s")
  print(
    "RESULT radius | circles completed | ball-to-line error mean / worst | "
    "ball path radius | robot path radius | time per circle"
  )
  for k, radius in enumerate(RADII):
    tried = pilot.attempted[:, k].sum().item()
    done = pilot.completed[:, k]
    if not tried:
      print(f"RESULT {radius:4.1f} m | not reached")
      continue
    steps = pilot.steps[:, k][done].clamp(min=1)
    print(
      f"RESULT {radius:4.1f} m | {int(done.sum())}/{int(tried)} "
      f"({done.sum().item() / tried:.0%}) | "
      f"{(pilot.err_sum[:, k][done] / steps).mean():.2f} / "
      f"{pilot.err_max[:, k][done].mean() if done.any() else float('nan'):.2f} m | "
      f"{(pilot.ball_radius_sum[:, k][done] / steps).mean():.2f} m | "
      f"{(pilot.robot_radius_sum[:, k][done] / steps).mean():.2f} m | "
      f"{(steps * dt).mean():.0f} s"
    )
  reasons: dict[str, int] = {}
  for r in pilot.reason:
    reasons[r] = reasons.get(r, 0) + 1
  for r, c in sorted(reasons.items(), key=lambda x: -x[1]):
    print(f"RESULT ended: {c:3d} x {r}")
  env.close()


if __name__ == "__main__":
  main()
