"""STEP 5: the learning algorithm (PPO). The defaults are usually fine to start with."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def mike_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(  # Observations -> actions.
      hidden_dims=(256, 128, 64),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,  # How randomly he explores at first.
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(  # Observations -> expected future reward.
      hidden_dims=(256, 128, 64),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(entropy_coef=0.01),
    experiment_name="mike_walk",
    logger="tensorboard",  # Keeps logs on this computer.
    num_steps_per_env=24,
    save_interval=50,
    max_iterations=3000,
  )
