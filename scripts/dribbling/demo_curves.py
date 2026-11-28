"""Watch the dribble follow the curved commands it was trained on.

Commands are drawn as in training: a random speed and direction every 2-8 s,
most of them turning at a steady rate (up to 1.2 rad/s). The ball's commanded
path until the next change is drawn as orange dots on the ground; the green
arrow is the command now and the blue arrow the ball's actual velocity.

Run with: uv run python scripts/dribbling/demo_curves.py <dribble.pt>
"""

import sys
from dataclasses import asdict

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.viewer import NativeMujocoViewer

TASK = "Mjlab-Dribble-Flat-Booster-K1"


def main() -> None:
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 1
  cfg.curriculum = {}
  cfg.episode_length_s = 120.0
  cfg.events.pop("push_robot", None)
  command = cfg.commands["ball_velocity"]
  command.resampling_time_range = (2.0, 8.0)
  command.speed_range = (0.4, 1.2)
  command.rel_standing_envs = 0.0
  command.rel_turning_envs = 0.8
  command.turn_rate_range = (-1.2, 1.2)
  command.viz_path_s = 8.0
  agent_cfg = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
  runner.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  NativeMujocoViewer(env, runner.get_inference_policy(device="cuda:0")).run()


if __name__ == "__main__":
  main()
