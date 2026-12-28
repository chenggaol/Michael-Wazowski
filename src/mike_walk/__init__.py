"""STEP 6: register the task, so train and play can find it by name."""

from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import mike_env_cfg
from .rl_cfg import mike_ppo_cfg

register_mjlab_task(
  task_id="Mike-Walk",
  env_cfg=mike_env_cfg(),
  play_env_cfg=mike_env_cfg(play=True),
  rl_cfg=mike_ppo_cfg(),
  runner_cls=MjlabOnPolicyRunner,
)
