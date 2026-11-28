"""Run our own walk (``Mjlab-Walk-Flat-Booster-K1`` ONNX) inside a ball-skill env.

The walk drives the 20 leg and arm joints and leaves the head alone; its input
is a 3-step history (oldest first, each term's frames together) of angular
velocity, gravity, the 20 joints' positions and velocities, its previous
output and the twist command. Same robot, gains, defaults and action scales as
the ball skills, so its output maps straight onto their 22-joint action; the
head entries come from whatever drives the head (here: hold ``head_target``).
"""

from __future__ import annotations

import onnx
import torch
from onnx import numpy_helper

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction

HISTORY = 3


def _floats(text: str) -> list[float]:
  return [float(x) for x in text.split(",")]


class OwnWalkPolicy:
  def __init__(self, onnx_path: str, env: ManagerBasedRlEnv):
    model = onnx.load(onnx_path)
    meta = {p.key: p.value for p in model.metadata_props}
    dev = env.device
    self.robot = env.scene["robot"]
    names = list(self.robot.joint_names)
    walk_joints = meta["action_joint_names"].split(",")
    self.ids = torch.tensor([names.index(n) for n in walk_joints], device=dev)
    head = [i for i, n in enumerate(names) if "Head" in n or "head" in n]
    self.head_ids = torch.tensor(head, device=dev)
    default_all = torch.tensor(_floats(meta["default_joint_pos"]), device=dev)
    self.default = default_all[self.ids]
    self.scale = torch.tensor(_floats(meta["action_scale"]), device=dev)
    action = env.action_manager.get_term("joint_pos")
    assert isinstance(action, JointPositionAction)
    scale, offset = action._scale, action._offset
    assert isinstance(scale, torch.Tensor) and isinstance(offset, torch.Tensor)
    self.env_scale = scale[0].clone()
    self.env_offset = offset[0].clone()
    env_joints = list(action.target_names)
    self.env_ids = torch.tensor([names.index(n) for n in env_joints], device=dev)
    self.head_target = self.robot.data.default_joint_pos[:, self.head_ids].clone()
    init = {
      i.name: torch.tensor(numpy_helper.to_array(i), device=dev)
      for i in model.graph.initializer
    }
    self.ops = []
    for node in model.graph.node:
      consts = [init[n] for n in node.input if n in init]
      attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
      self.ops.append((node.op_type, consts, attrs))
    n = env.num_envs
    self.last_action = torch.zeros(n, len(walk_joints), device=dev)
    self.history: list[torch.Tensor] | None = None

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

  def start(self, env_ids: torch.Tensor) -> None:
    """Start (or restart) these robots' walk: fresh history, no last action."""
    self.last_action[env_ids] = 0.0
    if self.history is not None:
      for frames in self.history:
        frames[env_ids] = 0.0

  def _terms(self, twist: torch.Tensor) -> list[torch.Tensor]:
    data = self.robot.data
    return [
      data.root_link_ang_vel_b,
      data.projected_gravity_b,
      data.joint_pos[:, self.ids] - self.default,
      data.joint_vel[:, self.ids],
      self.last_action,
      twist,
    ]

  def __call__(self, twist: torch.Tensor) -> torch.Tensor:
    """Twist [B, 3] (vx, vy, wz) -> an action for ``env`` (22 joints in a
    ball-skill env, the walk's own 20 in the walk env)."""
    terms = self._terms(twist)
    if self.history is None:
      self.history = [t[:, None].repeat(1, HISTORY, 1) for t in terms]
    else:
      # A robot whose frames are all zero has just started: fill with now.
      fresh = self.history[1].abs().sum(dim=(1, 2)) == 0
      for i, t in enumerate(terms):
        rolled = torch.cat([self.history[i][:, 1:], t[:, None]], dim=1)
        filled = t[:, None].repeat(1, HISTORY, 1)
        self.history[i] = torch.where(fresh[:, None, None], filled, rolled)
    obs = torch.cat([h.flatten(1) for h in self.history], dim=-1)
    out = self._forward(obs)
    self.last_action = out
    target = self.robot.data.joint_pos_target.clone()
    target[:, self.ids] = self.default + self.scale * out
    target[:, self.head_ids] = self.head_target
    return (target[:, self.env_ids] - self.env_offset) / self.env_scale
