"""Export a student checkpoint to ONNX, with the ball skills' metadata.

The input is one vector of 234 + 6 numbers: the ball-skill observation
(``policies/CONTROLLER_INTERFACE.md``, section 4) followed by the skill one-hot
in the order of ``skill_names``. The output is the 22 raw actions, as for an
expert; clamp them to +-``action_clip`` before use, as training did. Joint
names, defaults, scales and gains come from the dribble task, which shares
them with every ball skill.

Writes ``<checkpoint>.onnx`` next to the checkpoint.

Run with:
  uv run python scripts/dribbling/export_student_onnx.py <student_N.pt>
"""

import sys
from pathlib import Path

import onnxruntime as ort
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.tasks.dribbling.student import (
  OBS_DIM,
  SKILLS,
  StudentOnnxWrapper,
  StudentPolicy,
)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

METADATA_TASK = "Mjlab-Dribble-Flat-Booster-K1"


def main() -> None:
  ckpt_path = Path(sys.argv[1])
  ckpt = torch.load(ckpt_path, map_location="cpu")
  names = [s["name"] for s in ckpt["skills"]]
  assert names == [s.name for s in SKILLS], f"skill order changed: {names}"
  student = StudentPolicy()
  student.load_state_dict(ckpt["student"])
  student.eval()
  model = StudentOnnxWrapper(student)
  dummy = torch.zeros(1, OBS_DIM + len(SKILLS))
  out = ckpt_path.with_suffix(".onnx")
  torch.onnx.export(
    model,
    (dummy,),
    str(out),
    input_names=["obs"],
    output_names=["actions"],
    dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
    opset_version=17,
    dynamo=False,
  )
  cfg = load_env_cfg(METADATA_TASK, play=True)
  cfg.scene.num_envs = 1
  base = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  metadata = get_base_metadata(base, ckpt_path.parent.name)
  clip = load_rl_cfg(METADATA_TASK).clip_actions
  metadata["skill_names"] = names
  metadata["skill_onehot_offset"] = float(OBS_DIM)
  metadata["action_clip"] = float(clip) if clip is not None else float("inf")
  attach_metadata_to_onnx(str(out), metadata)
  base.close()

  # The exported graph must match the PyTorch student.
  x = torch.randn(64, OBS_DIM + len(SKILLS))
  x[:, OBS_DIM:] = torch.nn.functional.one_hot(
    torch.randint(len(SKILLS), (64,)), len(SKILLS)
  ).float()
  ref = model(x).detach().numpy()
  got = ort.InferenceSession(str(out)).run(None, {"obs": x.numpy()})[0]
  err = abs(ref - got).max()
  assert err < 1e-4, f"ONNX differs from PyTorch by {err}"
  print(f"Exported {out} (max ONNX/PyTorch difference {err:.1e})")


if __name__ == "__main__":
  main()
