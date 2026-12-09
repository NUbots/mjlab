"""RL configuration for the Booster K1 get-up-from-front task."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.tasks.get_up_front.get_up_front_env_cfg import STEPS_PER_ITER


def booster_k1_get_up_front_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """PPO runner configuration for the K1 get-up-from-front task."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "log",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      # Low: at 0.01 the action std grew back to its initial 1.0, and under
      # that much noise a stable kneel beat a stand that kept toppling.
      entropy_coef=0.002,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="k1_get_up_front",
    save_interval=500,
    num_steps_per_env=STEPS_PER_ITER,
    max_iterations=10_000,
  )
