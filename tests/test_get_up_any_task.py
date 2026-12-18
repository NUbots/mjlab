"""Tests for the get-up-from-any-pose pace terms and task configuration."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from conftest import get_test_device

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.tasks.get_up_any import mdp
from mjlab.tasks.get_up_any.config.booster_k1.env_cfgs import (
  booster_k1_get_up_any_env_cfg,
)
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul


def _fake_env(num_envs: int, step_dt: float = 1.0):
  data = SimpleNamespace(
    root_link_pos_w=torch.zeros(num_envs, 3),
    projected_gravity_b=torch.zeros(num_envs, 3),
    root_link_lin_vel_w=torch.zeros(num_envs, 3),
    root_link_ang_vel_w=torch.zeros(num_envs, 3),
  )

  class _Scene(dict):
    env_origins = torch.zeros(num_envs, 3)

  env = Mock()
  env.num_envs = num_envs
  env.device = "cpu"
  env.step_dt = step_dt
  env.scene = _Scene(robot=SimpleNamespace(data=data))
  env.extras = {"log": {}}
  return env, data


def test_trunk_speed_is_free_below_limits_and_ignores_horizontal():
  env, data = _fake_env(4)
  data.root_link_lin_vel_w[0] = torch.tensor([2.0, 2.0, 0.3])
  data.root_link_lin_vel_w[1, 2] = -0.6  # Twice the limit, downward.
  data.root_link_ang_vel_w[2, 1] = 4.0  # Twice the limit.
  data.root_link_lin_vel_w[3, 2] = 0.9  # Three times the limit.
  cost = mdp.trunk_speed_over_limit(env, vertical_limit=0.3, angular_limit=2.0)
  torch.testing.assert_close(cost, torch.tensor([0.0, 1.0, 1.0, 4.0]))


def test_reward_ramp_waits_for_assist_force():
  event = SimpleNamespace(params={"force": 12.0})
  reward = SimpleNamespace(weight=-5.0)
  env = Mock()
  env.event_manager.get_term_cfg.return_value = event
  env.reward_manager.get_term_cfg.return_value = reward
  params = {"reward_name": "r", "event_name": "e", "ramp_steps": 100}
  term = mdp.reward_ramp_after_assist(
    CurriculumTermCfg(func=mdp.reward_ramp_after_assist, params=params), env
  )

  weights = []
  for step, force in ((0, 12.0), (5000, 12.0), (6000, 0.0), (6050, 0.0), (9000, 0.0)):
    env.common_step_counter = step
    event.params["force"] = force
    term(env, torch.tensor([0]), **params)
    weights.append(reward.weight)
  assert weights == pytest.approx([0.0, 0.0, 0.0, -2.5, -5.0])


def test_get_up_quality_counts_falls_and_skips_standing_starts():
  env, data = _fake_env(4)
  params: dict[str, Any] = {"standing_height": 0.45, "fallen_height": 0.3}
  term = mdp.get_up_quality(MetricsTermCfg(func=mdp.get_up_quality, params=params), env)
  # Per env: stands and stays up; stands, falls, stands again; never stands;
  # starts standing, then falls.
  heights = [
    [0.1, 0.1, 0.1, 0.5],
    [0.1, 0.5, 0.1, 0.1],
    [0.5, 0.1, 0.1, 0.1],
    [0.5, 0.5, 0.1, 0.1],
  ]
  for i, row in enumerate(heights):
    z = torch.tensor(row)
    data.root_link_pos_w[:, 2] = z
    data.projected_gravity_b[:, 2] = -(z > 0.3).float()
    # Env 0's fastest motion comes after it first stands, so it must not count.
    data.root_link_lin_vel_w[0, 2] = float(i)
    term(env, **params)

  term.reset(torch.arange(4))
  data.root_link_pos_w[:, 2] = 0.1
  term(env, **params)
  assert "Metrics/get_up_success" not in env.extras["log"]  # Only 3 of 4 counted.
  term.reset(torch.arange(4))  # Four more, none of which stood.
  term(env, **params)

  log = env.extras["log"]
  assert log["Metrics/get_up_success"].item() == pytest.approx(2 / 7)
  assert log["Metrics/get_up_time_s"].item() == pytest.approx((3 + 2) / 2)
  assert log["Metrics/get_up_fall_rate"].item() == pytest.approx(1 / 2)
  # Env 0 peaked at 2 m/s up to standing, then at 3 m/s in its next episode.
  assert log["Metrics/get_up_peak_vertical_speed"].item() == pytest.approx(5 / 7)


def test_k1_env_holds_back_speed_penalty_and_logs_quality():
  cfg = booster_k1_get_up_any_env_cfg()
  cfg.scene.num_envs = 4
  cfg.events["reset_settled"].params.update(bank_size=4, standing_fraction=0.0)
  cfg.episode_length_s = 0.1
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  try:
    env.reset()
    action = torch.zeros(4, env.action_manager.total_action_dim, device=env.device)
    for _ in range(env.max_episode_length + 1):
      _, reward, *_ = env.step(action)
      assert torch.isfinite(reward).all()
    assert env.reward_manager.get_term_cfg("trunk_speed").weight == 0.0
    assert env.extras["log"]["Metrics/get_up_success"].item() == 0.0
  finally:
    env.close()


def test_tilt_free_heading_is_the_heading_before_the_fall():
  half_pi = torch.pi / 2
  yaw = torch.tensor([0.0, 1.0, -2.5, 3.0])
  zeros = torch.zeros(4)
  heading = quat_from_euler_xyz(zeros, zeros, yaw)
  for roll, pitch in ((0.0, 0.0), (0.0, half_pi), (0.0, -half_pi), (half_pi, 0.0)):
    # Tip over about a world-horizontal axis, from upright at ``yaw``.
    tilt = quat_from_euler_xyz(torch.full((4,), roll), torch.full((4,), pitch), zeros)
    got = mdp.tilt_free_heading(quat_mul(tilt, heading))
    torch.testing.assert_close(torch.sin(got), torch.sin(yaw))
    torch.testing.assert_close(torch.cos(got), torch.cos(yaw))
  # Rolling over from face down to face up flips it.
  face_down = quat_from_euler_xyz(zeros[:1], torch.tensor([half_pi]), zeros[:1])
  roll_over = quat_from_euler_xyz(zeros[:1], zeros[:1], torch.tensor([torch.pi]))
  flipped = mdp.tilt_free_heading(quat_mul(face_down, roll_over))
  assert torch.cos(flipped).item() == pytest.approx(-1.0, abs=1e-5)


def test_k1_fall_heading_is_recorded_at_reset():
  cfg = booster_k1_get_up_any_env_cfg()
  cfg.scene.num_envs = 8
  cfg.events["reset_settled"].params.update(bank_size=8, standing_fraction=1.0)
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  try:
    obs, _ = env.reset()
    term = env.reward_manager.get_term_cfg("fall_heading").func
    # Right after reset the robot faces exactly its recorded heading.
    torch.testing.assert_close(term.error(), torch.zeros(8, device=env.device))
    assert term.reference.std() > 0.0
    err = mdp.fall_heading_error(env)
    torch.testing.assert_close(err[:, 1], torch.ones(8, device=env.device))
    for group in ("actor", "critic"):
      assert "fall_heading_error" in env.observation_manager.active_terms[group]

    # Standing starts facing backwards still earn something, and more for
    # having turned part of the way back.
    standing = env.scene["robot"].data.root_link_pos_w[:, 2] > 0.4
    assert standing.any()
    params = env.reward_manager.get_term_cfg("fall_heading").params
    term.reference[:] = term.reference + torch.pi
    backwards = term(env, **params)[standing]
    term.reference[:] = term.reference - 0.5
    turned = term(env, **params)[standing]
    assert (backwards >= 0.0).all() and (turned > backwards).all()
  finally:
    env.close()


def test_k1_arm_randomization_covers_both_models():
  cfg = booster_k1_get_up_any_env_cfg()
  cfg.scene.num_envs = 32
  cfg.events["reset_settled"].params.update(
    bank_size=32, settle_time_s=0.5, lying_max_height=1.0, standing_fraction=0.0
  )
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  try:
    env.reset()
    robot = env.scene["robot"]
    limits = env.sim.model.jnt_range[:, robot.indexing.joint_ids]
    for name, axis, sign in (("Left_Elbow_Yaw", 1, 1), ("Right_Elbow_Yaw", 0, -1)):
      inner = sign * limits[:, robot.joint_names.index(name), axis]
      assert ((inner >= 0.0) & (inner <= 0.78)).all()
      assert inner.std() > 0.0
      # The other end is untouched.
      outer = sign * limits[:, robot.joint_names.index(name), 1 - axis]
      torch.testing.assert_close(outer, torch.full_like(outer, -2.25))

    model = env.sim.mj_model
    for side, sign in (("left", 1), ("right", -1)):
      hand = model.geom(f"robot/{side}_hand_collision").id
      radius, half_length = env.sim.model.geom_size[:, hand, :2].unbind(-1)
      assert 0.021 <= radius.min() < radius.max() <= 0.031
      assert 0.04 <= half_length.min() < half_length.max() <= 0.0701
      tip = model.geom(f"robot/{side}_hand_end_collision").id
      shift = sign * env.sim.model.geom_pos[:, tip, 1]
      assert -0.055 <= shift.min() < shift.max() <= 0.0

    # A share of envs have Booster's arms on every count at once.
    left = env.sim.model.geom_size[:, model.geom("robot/left_hand_collision").id]
    booster = limits[:, robot.joint_names.index("Left_Elbow_Yaw"), 1] == 0.0
    assert 0 < booster.sum() < env.num_envs
    assert (left[booster, 1] >= left[:, 1].max() - 1e-6).all()

    # Pretend every banked fall ended with the arms outside the narrow limits.
    reset_term = env.event_manager.get_term_cfg("reset_settled").func
    reset_term._bank["joint_pos"][:] = 5.0
    env.reset()
    assert (robot.data.joint_pos <= limits[..., 1] + 1e-5).all()
  finally:
    env.close()


def test_k1_play_keeps_speed_penalty_without_curriculum():
  cfg = booster_k1_get_up_any_env_cfg(play=True)
  assert "trunk_speed" not in cfg.curriculum
  assert cfg.rewards["trunk_speed"].weight < 0.0
