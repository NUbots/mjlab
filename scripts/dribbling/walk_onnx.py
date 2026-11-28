"""Run an externally trained K1 walking policy (ONNX) inside this repo's K1.

The walk policy was trained in booster_mjlab with a different robot setup:
its own PD gains, default pose and action scale, a 75-number observation with
no history, and a twist command (vx, vy, wz). Its ONNX metadata carries the
gains, defaults and scales. ``walk_env_cfg`` gives the K1 here those gains;
``WalkPolicy`` builds the observation the network expects and converts its
output into this repo's action convention, so nothing else has to change.
"""

from __future__ import annotations

from dataclasses import replace

import onnx
import torch
from onnx import numpy_helper

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg


def _metadata(model: onnx.ModelProto) -> dict[str, str]:
  return {p.key: p.value for p in model.metadata_props}


def _floats(text: str) -> list[float]:
  return [float(x) for x in text.split(",")]


def walk_env_cfg(cfg: ManagerBasedRlEnvCfg, onnx_path: str) -> ManagerBasedRlEnvCfg:
  """Give the robot in ``cfg`` the walk policy's PD gains, with no delay."""
  meta = _metadata(onnx.load(onnx_path))
  names = meta["joint_names"].split(",")
  kp = dict(zip(names, _floats(meta["joint_stiffness"]), strict=True))
  kd = dict(zip(names, _floats(meta["joint_damping"]), strict=True))
  # One representative joint per actuator group in k1_constants.
  groups = {
    "Hip_Pitch": "Left_Hip_Pitch",
    "Hip_Roll": "Left_Hip_Roll",
    "Hip_Yaw": "Left_Hip_Yaw",
    "Knee": "Left_Knee_Pitch",
    "Ankle": "Left_Ankle_Pitch",
    "Shoulder": "Left_Shoulder_Pitch",
    "Head": "Head_Yaw",
  }
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  actuators = []
  for act in robot.articulation.actuators:
    key = next(
      k for k in groups if any(k.lower() in e.lower() for e in act.target_names_expr)
    )
    joint = groups[key]
    actuators.append(
      replace(
        act, stiffness=kp[joint], damping=kd[joint], delay_min_lag=0, delay_max_lag=0
      )
    )
  robot.articulation = replace(robot.articulation, actuators=tuple(actuators))
  return cfg


class WalkPolicy:
  """The ONNX walk network as a torch module over a batch of environments."""

  def __init__(self, onnx_path: str, env: ManagerBasedRlEnv):
    model = onnx.load(onnx_path)
    meta = _metadata(model)
    dev = env.device
    self.env = env
    self.robot = env.scene["robot"]
    self.default = torch.tensor(_floats(meta["default_joint_pos"]), device=dev)
    self.scale = torch.tensor(_floats(meta["action_scale"]), device=dev)
    action = env.action_manager.get_term("joint_pos")
    self.env_scale = action._scale[0].clone()
    self.env_offset = action._offset[0].clone()
    # Head_Yaw / Head_Pitch there are AAHead_yaw / Head_pitch here; the order
    # of all 22 joints is otherwise identical.
    theirs = [
      n.lower().replace("aa", "").replace("a", "")
      for n in meta["joint_names"].split(",")
    ]
    ours = [
      n.lower().replace("aa", "").replace("a", "") for n in self.robot.joint_names
    ]
    assert theirs == ours, (theirs, ours)

    init = {
      i.name: torch.tensor(numpy_helper.to_array(i), device=dev)
      for i in model.graph.initializer
    }
    self.ops = []
    for node in model.graph.node:
      consts = [init[n] for n in node.input if n in init]
      attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
      self.ops.append((node.op_type, consts, attrs))
    self.last_action = torch.zeros(env.num_envs, 22, device=dev)

  def _forward(self, x: torch.Tensor) -> torch.Tensor:
    for op, consts, attrs in self.ops:
      if op == "Sub":
        x = x - consts[0]
      elif op == "Div":
        x = x / consts[0]
      elif op == "Gemm":
        x = x @ consts[0].T + consts[1]
      elif op == "Elu":
        x = torch.nn.functional.elu(x, alpha=attrs.get("alpha", 1.0))
      else:
        raise NotImplementedError(op)
    return x

  def reset(self, env_ids: torch.Tensor) -> None:
    self.last_action[env_ids] = 0.0

  def __call__(self, twist: torch.Tensor) -> torch.Tensor:
    """Twist command [B, 3] (vx, vy, wz) -> an action for this repo's env."""
    data = self.robot.data
    obs = torch.cat(
      [
        data.root_link_ang_vel_b,
        data.projected_gravity_b,
        data.joint_pos - self.default,
        data.joint_vel,
        self.last_action,
        twist,
      ],
      dim=-1,
    )
    action = self._forward(obs)
    self.last_action = action
    target = self.default + self.scale * action
    return (target - self.env_offset) / self.env_scale
