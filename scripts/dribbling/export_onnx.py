"""Export one checkpoint to ONNX, with the same metadata training attaches.

Training exports only its latest checkpoint; use this for a checkpoint picked
by test. The file is written next to the checkpoint as ``<checkpoint>.onnx``.

Run with:
  uv run python scripts/dribbling/export_onnx.py <task> <checkpoint.pt>
"""

import sys
from dataclasses import asdict
from pathlib import Path

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def main() -> None:
  task, ckpt = sys.argv[1], Path(sys.argv[2])
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = 1
  agent_cfg = load_rl_cfg(task)
  base = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device="cpu")
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cpu")
  filename = f"{ckpt.stem}.onnx"
  runner.export_policy_to_onnx(str(ckpt.parent), filename)
  attach_metadata_to_onnx(
    str(ckpt.parent / filename), get_base_metadata(base, f"{ckpt.parent.name}")
  )
  print(f"Exported {ckpt.parent / filename}")
  env.close()


if __name__ == "__main__":
  main()
