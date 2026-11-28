from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import booster_k1_dribble_task_env_cfg
from .kick_env_cfgs import (
  booster_k1_kick_air_env_cfg,
  booster_k1_kick_env_cfg,
  booster_k1_kick_power_env_cfg,
  booster_k1_kick_stride_env_cfg,
)
from .receive_env_cfgs import (
  booster_k1_first_touch_env_cfg,
  booster_k1_first_touch_pass_env_cfg,
  booster_k1_receive_env_cfg,
  booster_k1_receive_walk_env_cfg,
)
from .rl_cfg import booster_k1_dribble_ppo_runner_cfg
from .walk_env_cfgs import booster_k1_walk_ball_env_cfg, booster_k1_walk_env_cfg

register_mjlab_task(
  task_id="Mjlab-Dribble-Flat-Booster-K1",
  env_cfg=booster_k1_dribble_task_env_cfg(),
  play_env_cfg=booster_k1_dribble_task_env_cfg(play=True),
  rl_cfg=booster_k1_dribble_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Kick-Flat-Booster-K1",
  env_cfg=booster_k1_kick_env_cfg(),
  play_env_cfg=booster_k1_kick_env_cfg(play=True),
  rl_cfg=booster_k1_dribble_ppo_runner_cfg(
    experiment_name="k1_kick",
    max_iterations=12_000,
  ),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-KickStride-Flat-Booster-K1",
  env_cfg=booster_k1_kick_stride_env_cfg(),
  play_env_cfg=booster_k1_kick_stride_env_cfg(play=True),
  rl_cfg=booster_k1_dribble_ppo_runner_cfg(
    experiment_name="k1_kick_stride", max_iterations=4_000
  ),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Receive-Flat-Booster-K1",
  env_cfg=booster_k1_receive_env_cfg(),
  play_env_cfg=booster_k1_receive_env_cfg(play=True),
  rl_cfg=booster_k1_dribble_ppo_runner_cfg(
    experiment_name="k1_receive", max_iterations=12_000
  ),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-ReceiveWalk-Flat-Booster-K1",
  env_cfg=booster_k1_receive_walk_env_cfg(),
  play_env_cfg=booster_k1_receive_walk_env_cfg(play=True),
  rl_cfg=booster_k1_dribble_ppo_runner_cfg(
    experiment_name="k1_receive_walk", max_iterations=4_000
  ),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-KickPower-Flat-Booster-K1",
  env_cfg=booster_k1_kick_power_env_cfg(),
  play_env_cfg=booster_k1_kick_power_env_cfg(play=True),
  rl_cfg=booster_k1_dribble_ppo_runner_cfg(
    experiment_name="k1_kick_power", max_iterations=4_000
  ),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-KickAir-Flat-Booster-K1",
  env_cfg=booster_k1_kick_air_env_cfg(),
  play_env_cfg=booster_k1_kick_air_env_cfg(play=True),
  rl_cfg=booster_k1_dribble_ppo_runner_cfg(
    experiment_name="k1_kick_air", max_iterations=3000
  ),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-FirstTouch-Flat-Booster-K1",
  env_cfg=booster_k1_first_touch_env_cfg(),
  play_env_cfg=booster_k1_first_touch_env_cfg(play=True),
  rl_cfg=booster_k1_dribble_ppo_runner_cfg(
    experiment_name="k1_first_touch", max_iterations=4000
  ),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-FirstTouchPass-Flat-Booster-K1",
  env_cfg=booster_k1_first_touch_pass_env_cfg(),
  play_env_cfg=booster_k1_first_touch_pass_env_cfg(play=True),
  rl_cfg=booster_k1_dribble_ppo_runner_cfg(
    experiment_name="k1_first_touch_pass", max_iterations=4000
  ),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Walk-Flat-Booster-K1",
  env_cfg=booster_k1_walk_env_cfg(),
  play_env_cfg=booster_k1_walk_env_cfg(play=True),
  rl_cfg=booster_k1_dribble_ppo_runner_cfg(
    experiment_name="k1_walk",
    max_iterations=6_000,
  ),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-WalkBall-Flat-Booster-K1",
  env_cfg=booster_k1_walk_ball_env_cfg(),
  play_env_cfg=booster_k1_walk_ball_env_cfg(play=True),
  rl_cfg=booster_k1_dribble_ppo_runner_cfg(
    experiment_name="k1_walk_ball",
    max_iterations=8_000,
  ),
  runner_cls=VelocityOnPolicyRunner,
)
