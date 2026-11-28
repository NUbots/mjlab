"""Demo: receive a pass, dribble through cones, shoot at a small goal.

One K1 and three policies with a scripted "operator" switching between them:

1. receive  - a pass is rolled at the robot; the receive policy traps it;
2. dribble  - the dribble policy is steered through a slalom of cones by
              pointing its ball-velocity command at the next gap;
3. shoot    - the kick policy is commanded to send the ball at the goal.

The cones and the goal are visual only (nothing collides with them); the
script reports whether the ball passed each gap and went in.

Run with:
  uv run python scripts/dribbling/demo_receive_dribble_shoot.py \
      <receive.pt> <dribble.pt> <kick.pt> [--headless N]

``--headless N`` runs N attempts without a window and prints the outcomes.
"""

import sys
from dataclasses import asdict

import mujoco
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp import ReceiveCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.viewer import NativeMujocoViewer, ViewerConfig

TASK = "Mjlab-Receive-Flat-Booster-K1"

# Layout, in metres, robot starting at the origin facing +x.
CONES_X = (1.6, 2.6, 3.6, 4.6)
GAP_Y = 0.55  # The ball goes round each cone this far to the side.
SHOOT_FROM = (5.6, 0.0)
GOAL_X = 8.5
GOAL_HALF_WIDTH = 0.6
GOAL_HEIGHT = 0.6

DRIBBLE_SPEED = 0.8
SHOT_SPEED = 4.5
WAYPOINT_RADIUS = 0.3
RECEIVE_TIMEOUT_S = 6.0
ATTEMPT_S = 45.0


def _waypoints() -> list[tuple[float, float]]:
  """Ball waypoints: alongside each cone on alternating sides, then the spot."""
  points = [(x, GAP_Y if i % 2 == 0 else -GAP_Y) for i, x in enumerate(CONES_X)]
  return [*points, SHOOT_FROM]


def _add_props(spec: mujoco.MjSpec) -> None:
  """Cones and a goal frame. Visual only: no contact with anything."""
  world = spec.worldbody
  for i, x in enumerate(CONES_X):
    world.add_geom(
      name=f"cone_{i}",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      size=(0.07, 0.14, 0.0),
      pos=(x, 0.0, 0.14),
      rgba=(1.0, 0.45, 0.0, 1.0),
      contype=0,
      conaffinity=0,
    )
  white = (0.95, 0.95, 0.95, 1.0)
  for name, y in (("left", GOAL_HALF_WIDTH), ("right", -GOAL_HALF_WIDTH)):
    world.add_geom(
      name=f"goal_post_{name}",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      size=(0.03, GOAL_HEIGHT / 2, 0.0),
      pos=(GOAL_X, y, GOAL_HEIGHT / 2),
      rgba=white,
      contype=0,
      conaffinity=0,
    )
  world.add_geom(
    name="goal_crossbar",
    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
    size=(0.03, 0.0, 0.0),
    fromto=(
      GOAL_X,
      -GOAL_HALF_WIDTH,
      GOAL_HEIGHT,
      GOAL_X,
      GOAL_HALF_WIDTH,
      GOAL_HEIGHT,
    ),
    rgba=white,
    contype=0,
    conaffinity=0,
  )


class Operator:
  """Chooses the policy and its command each step, as a human operator would."""

  def __init__(self, base: ManagerBasedRlEnv, policies: dict, verbose: bool = True):
    self.base = base
    self.policies = policies
    self.verbose = verbose
    self.rx = base.command_manager.get_term("ball_velocity")
    assert isinstance(self.rx, ReceiveCommand)
    self.robot, self.ball = base.scene["robot"], base.scene["ball"]
    self.origin = base.scene.env_origins[0, :2]
    self.waypoints = torch.tensor(_waypoints(), device=base.device)
    self.results: list[dict] = []
    self._start()

  def _start(self) -> None:
    self.phase = "receive"
    self.index = 0
    self.gaps = 0
    self.shot_step = -1
    self.scored = False
    self.cross: tuple[float, float] | None = None
    self.done = False
    self.fell = False
    self.last_side = 0.0
    if self.verbose:
      print("[demo] new attempt: receive", flush=True)

  def _say(self, text: str) -> None:
    if self.verbose:
      print(
        f"[demo] t={self.base.episode_length_buf[0].item() * 0.02:5.1f}s {text}",
        flush=True,
      )

  def _finish(self, reason: str) -> None:
    if self.done:
      return
    self.done = True
    self.results.append(
      {
        "gaps": self.gaps,
        "shot": self.shot_step >= 0,
        "goal": self.scored,
        "fell": self.fell,
        "end": reason,
        "cross": self.cross,
      }
    )
    self._say(
      f"attempt over ({reason}): gaps {self.gaps}/{len(CONES_X)}, "
      f"goal {'YES' if self.scored else 'no'}"
    )

  def __call__(self, obs) -> torch.Tensor:
    step = int(self.base.episode_length_buf[0].item())
    if step <= 1 and (self.done or self.phase != "receive" or self.index):
      # The environment has reset (time-out or fall): start again.
      if not self.done:
        self.fell = True
        self._finish("fell")
      self._start()
    ball = self.ball.data.root_link_pos_w[0, :2] - self.origin
    command = torch.zeros(2, device=self.base.device)

    if self.phase == "receive":
      if self.rx.settled[0] or step * 0.02 > RECEIVE_TIMEOUT_S:
        self._say(
          "ball trapped -> dribble"
          if self.rx.settled[0]
          else "receive timed out -> dribble"
        )
        self.phase = "dribble"
    if self.phase == "dribble":
      target = self.waypoints[self.index]
      if torch.norm(target - ball) < WAYPOINT_RADIUS:
        self.index += 1
        if self.index == len(self.waypoints):
          self._say("at the shooting spot -> shoot")
          self.phase = "shoot"
          self.shot_step = step
        else:
          target = self.waypoints[self.index]
      if self.phase == "dribble":
        direction = (target - ball) / torch.norm(target - ball).clamp(min=1e-6)
        command = DRIBBLE_SPEED * direction
    if self.phase == "shoot":
      goal = torch.tensor([GOAL_X, 0.0], device=self.base.device)
      command = SHOT_SPEED * (goal - ball) / torch.norm(goal - ball).clamp(min=1e-6)
      if self.cross is None and ball[0] > GOAL_X:
        # Where the ball crossed the goal line: (sideways, height), metres.
        self.cross = (ball[1].item(), self.ball.data.root_link_pos_w[0, 2].item())
      if not self.scored and ball[0] > GOAL_X and abs(ball[1].item()) < GOAL_HALF_WIDTH:
        height = self.ball.data.root_link_pos_w[0, 2].item()
        if height < GOAL_HEIGHT:
          self.scored = True
          self._say("GOAL")
      if step - self.shot_step > 250 or (ball[0] > GOAL_X + 0.5 and not self.done):
        self._finish("shot taken")

    # Count the slalom gaps: the ball passing each cone on the intended side.
    for i, x in enumerate(CONES_X):
      side = GAP_Y if i % 2 == 0 else -GAP_Y
      dribbling = self.phase != "receive"
      if dribbling and self.gaps == i and ball[0] > x and ball[1].item() * side > 0:
        self.gaps += 1
        self._say(f"round cone {i + 1}")

    self.rx.vel_command_w[0, :2] = command
    name = {"receive": "receive", "dribble": "dribble", "shoot": "kick"}[self.phase]
    return self.policies[name](obs)


def make_env(device: str) -> tuple[ManagerBasedRlEnv, RslRlVecEnvWrapper]:
  """The demo's single environment: robot at the origin, pass from ahead."""
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 1
  cfg.curriculum = {}
  cfg.episode_length_s = ATTEMPT_S
  cfg.events.pop("push_robot", None)
  # The robot starts at the origin facing the cones; the pass comes from ahead.
  reset = cfg.events["reset_robot_and_ball"].params
  reset["robot_xy_range"] = (0.0, 0.0)
  reset["robot_yaw_range"] = (0.0, 0.0)
  pass_params = cfg.events["launch_pass"].params
  pass_params["distance_range"] = (2.5, 3.0)
  pass_params["bearing_range"] = (-0.3, 0.3)
  pass_params["offset_range"] = (-0.2, 0.2)
  pass_params["arrival_speed_range"] = (1.5, 2.2)
  original_spec_fn = cfg.scene.spec_fn

  def spec_fn(spec: mujoco.MjSpec) -> None:
    if original_spec_fn is not None:
      original_spec_fn(spec)
    _add_props(spec)

  cfg.scene.spec_fn = spec_fn
  cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
  cfg.viewer.lookat = (4.0, 0.0, 0.3)
  cfg.viewer.distance = 8.5
  cfg.viewer.elevation = -35.0
  cfg.viewer.azimuth = 110.0

  agent_cfg = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=cfg, device=device)
  return base, RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)


def run_headless(
  base: ManagerBasedRlEnv, env: RslRlVecEnvWrapper, operator: Operator, n: int
) -> None:
  """Run ``n`` attempts without a window and print the outcomes."""
  obs, _ = env.reset()
  with torch.no_grad():
    while len(operator.results) < n:
      obs, _, _, _ = env.step(operator(obs))
      if operator.done and int(base.episode_length_buf[0]) > 5:
        # Do not wait out the clock between attempts.
        obs, _ = env.reset()
        operator._start()
  goals = sum(r["goal"] for r in operator.results)
  shots = sum(r["shot"] for r in operator.results)
  falls = sum(r["fell"] for r in operator.results)
  gaps = sum(r["gaps"] for r in operator.results) / n
  print(
    f"RESULT {n} attempts: shots taken {shots}, goals {goals}, falls {falls}, "
    f"cones rounded {gaps:.1f}/{len(CONES_X)} on average"
  )
  # Why shots missed: wide, over the bar, or never reached the line.
  misses = [r for r in operator.results if r["shot"] and not r["goal"]]
  wide = sum(1 for r in misses if r["cross"] and abs(r["cross"][0]) >= GOAL_HALF_WIDTH)
  high = sum(
    1
    for r in misses
    if r["cross"]
    and abs(r["cross"][0]) < GOAL_HALF_WIDTH
    and r["cross"][1] >= GOAL_HEIGHT
  )
  short = sum(1 for r in misses if r["cross"] is None)
  print(
    f"RESULT missed shots {len(misses)}: wide {wide}, over the bar {high}, "
    f"did not reach the goal line {short}"
  )


def main() -> None:
  args = sys.argv[1:]
  headless = 0
  if "--headless" in args:
    i = args.index("--headless")
    headless = int(args[i + 1])
    del args[i : i + 2]
  receive_ckpt, dribble_ckpt, kick_ckpt = args[:3]

  device = "cuda:0"
  base, env = make_env(device)
  agent_cfg = load_rl_cfg(TASK)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  policies = {}
  for name, ckpt in (
    ("receive", receive_ckpt),
    ("dribble", dribble_ckpt),
    ("kick", kick_ckpt),
  ):
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=device)
    policies[name] = runner.get_inference_policy(device=device)

  operator = Operator(base, policies, verbose=True)
  if headless:
    run_headless(base, env, operator, headless)
    env.close()
    return
  NativeMujocoViewer(env, operator).run()


if __name__ == "__main__":
  main()
