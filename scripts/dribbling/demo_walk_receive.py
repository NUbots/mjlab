"""Demo: walk, then receive a pass on the move.

One K1, two policies. It walks forward under the external walking policy;
a pass is then rolled at it and control switches to the receive policy in the
same instant, as it would when a team-mate plays the ball. The two policies
use different PD gains, so the gains are switched with the policy.

Run with:
  uv run python scripts/dribbling/demo_walk_receive.py <receive.pt> [--headless N]
"""

import os
import sys
from dataclasses import asdict
from pathlib import Path

import onnx
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling import mdp
from mjlab.tasks.dribbling.config.booster_k1.env_cfgs import BALL_RADIUS
from mjlab.tasks.dribbling.mdp import ReceiveCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.viewer import NativeMujocoViewer

sys.path.insert(0, str(Path(__file__).parent))
from walk_onnx import WalkPolicy  # noqa: E402

TASK = "Mjlab-Receive-Flat-Booster-K1"
# Override with the WALK_ONNX environment variable to try another walk.
WALK_ONNX = os.environ.get(
  "WALK_ONNX", "policies/k1_walk_booster_mjlab/booster_mjlab_walk.onnx"
)
WALK_SPEED = 0.7
WALK_S = 3.0  # Walk this long before the pass is played.
HOLD_S = 2.5  # Watch the trapped ball this long before starting again.
ATTEMPT_S = 14.0
PASS = {
  "distance_range": (2.5, 3.2),
  "bearing_range": (-0.35, 0.35),
  "offset_range": (-0.2, 0.2),
  "arrival_speed_range": (1.5, 2.3),
  "ball_radius": BALL_RADIUS,
}


class Gains:
  """Switches every actuator between the walk policy's gains and this repo's."""

  def __init__(self, base: ManagerBasedRlEnv):
    meta = {p.key: p.value for p in onnx.load(WALK_ONNX).metadata_props}
    kp = [float(x) for x in meta["joint_stiffness"].split(",")]
    kd = [float(x) for x in meta["joint_damping"].split(",")]
    robot = base.scene["robot"]
    names = list(robot.joint_names)
    self.sets = []
    for act in robot.actuators:
      ids = [names.index(n) for n in act.target_names]
      walk_kp = torch.tensor([kp[i] for i in ids], device=base.device)
      walk_kd = torch.tensor([kd[i] for i in ids], device=base.device)
      self.sets.append(
        (act, act.stiffness.clone(), act.damping.clone(), walk_kp, walk_kd)
      )

  def use(self, walk: bool) -> None:
    for act, own_kp, own_kd, walk_kp, walk_kd in self.sets:
      act.stiffness[:] = walk_kp if walk else own_kp
      act.damping[:] = walk_kd if walk else own_kd


class Operator:
  def __init__(self, base: ManagerBasedRlEnv, receive, verbose: bool):
    self.base, self.receive, self.verbose = base, receive, verbose
    self.walk = WalkPolicy(WALK_ONNX, base)
    self.gains = Gains(base)
    self.rx = base.command_manager.get_term("ball_velocity")
    assert isinstance(self.rx, ReceiveCommand)
    self.twist = torch.tensor([[WALK_SPEED, 0.0, 0.0]], device=base.device)
    self.ids = torch.zeros(1, dtype=torch.long, device=base.device)
    self.results: list[dict] = []
    self.calls = 0
    self._start()

  def _say(self, text: str) -> None:
    if self.verbose:
      t = self.base.episode_length_buf[0].item() * self.base.step_dt
      print(f"[walk-receive] t={t:4.1f}s {text}", flush=True)

  def _start(self) -> None:
    self.phase = "walk"
    self.settled_step = -1
    self.recorded = False
    self.walk.reset(self.ids)
    self.gains.use(walk=True)

  def _record(self, fell: bool) -> None:
    if self.recorded:
      return
    self.recorded = True
    trapped = bool(self.rx.settled[0]) and not fell
    self.results.append(
      {"trapped": trapped, "fell": fell, "walk_fell": fell and self.phase == "walk"}
    )
    self._say(f"attempt over: {'fell' if fell else 'trapped' if trapped else 'missed'}")

  def __call__(self, obs) -> torch.Tensor:
    base = self.base
    step = int(base.episode_length_buf[0].item())
    if step <= 1 and (self.phase != "walk" or self.calls > 5):
      self._record(fell=not self.recorded)
      self._start()
    self.calls = 0 if step <= 1 else self.calls + 1
    t = step * base.step_dt
    if self.phase == "walk":
      if t >= WALK_S:
        speed = base.scene["robot"].data.root_link_lin_vel_w[0, :2].norm().item()
        mdp.launch_pass(base, self.ids, **PASS)
        self.gains.use(walk=False)
        self.phase = "receive"
        self._say(f"pass played while walking at {speed:.2f} m/s -> receive policy")
      else:
        return self.walk(self.twist)
    if self.phase == "receive":
      if self.rx.settled[0] and self.settled_step < 0:
        self.settled_step = step
        self._say("ball trapped and held")
      held = (
        self.settled_step >= 0 and (step - self.settled_step) * base.step_dt > HOLD_S
      )
      if held or t > ATTEMPT_S:
        self._record(fell=False)
        base._reset_idx(self.ids)
        self._start()
        self.calls = 0
        return torch.zeros(1, base.action_manager.total_action_dim, device=base.device)
    return self.receive(obs)


def main() -> None:
  args = sys.argv[1:]
  headless = 0
  if "--headless" in args:
    i = args.index("--headless")
    headless = int(args[i + 1])
    del args[i : i + 2]
  ckpt = args[0]

  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 1
  cfg.curriculum = {}
  cfg.episode_length_s = 60.0
  cfg.events.pop("push_robot", None)
  # No pass at reset: the ball waits out of the way until the operator plays it.
  cfg.events.pop("launch_pass")
  reset = cfg.events["reset_robot_and_ball"].params
  reset["robot_xy_range"] = (0.0, 0.0)
  reset["robot_yaw_range"] = (0.0, 0.0)
  reset["ball_distance_range"] = (9.0, 9.0)
  reset["ball_bearing_range"] = (1.2, 1.2)

  agent_cfg = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  operator = Operator(base, runner.get_inference_policy(device="cuda:0"), True)

  if not headless:
    NativeMujocoViewer(env, operator).run()
    return
  obs, _ = env.reset()
  with torch.no_grad():
    while len(operator.results) < headless:
      obs, _, _, _ = env.step(operator(obs))
  n = len(operator.results)
  print(
    f"RESULT {n} attempts: trapped {sum(r['trapped'] for r in operator.results)}, "
    f"fell {sum(r['fell'] for r in operator.results)} "
    f"(of which while still walking {sum(r['walk_fell'] for r in operator.results)})"
  )
  env.close()


if __name__ == "__main__":
  main()
