"""STEP 2: the environment. What Mike sees, does, is asked to do and is paid for."""

import math

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Noise
from mjlab.viewer import ViewerConfig

from . import rewards as my_rewards
from .commands import SpeedCommandCfg
from .robot import ACTION_SCALE, mike_robot_cfg


def mike_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  # --- Scene: flat floor, Mike, and a sensor for his feet touching the floor ---
  feet_contact = ContactSensorCfg(
    name="feet_contact",
    primary=ContactMatch(
      mode="body", pattern=("Right_foot", "Left_foot"), entity="robot"
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  scene = SceneCfg(
    terrain=TerrainEntityCfg(terrain_type="plane"),
    entities={"robot": mike_robot_cfg()},
    sensors=(feet_contact,),
    num_envs=1,  # Set from the command line when training.
  )

  # --- Observations: what the policy sees (72 numbers) ---
  # Noise imitates imperfect real sensors.
  policy_obs = {
    "body_velocity": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
      noise=Noise(n_min=-0.1, n_max=0.1),
    ),
    "turn_rate": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Noise(n_min=-0.2, n_max=0.2),
    ),
    "gravity": ObservationTermCfg(
      func=mdp.projected_gravity, noise=Noise(n_min=-0.05, n_max=0.05)
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel, noise=Noise(n_min=-0.01, n_max=0.01)
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel, noise=Noise(n_min=-1.5, n_max=1.5)
    ),
    "last_action": ObservationTermCfg(func=mdp.last_action),
    "command": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "speed"}
    ),
    # TODO: a real robot can't measure body_velocity directly. Remove it from the
    # actor (keep it in the critic) before trying this on hardware.
  }
  observations = {
    # The actor is the policy. The critic only helps during training, so it gets
    # clean values and may be given extra information.
    "actor": ObservationGroupCfg(terms=policy_obs, enable_corruption=not play),
    "critic": ObservationGroupCfg(terms={**policy_obs}, enable_corruption=False),
  }

  # --- Actions: what the policy controls (20 joint targets) ---
  actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),  # TODO: legs only (hip, knee, ankle) is easier to learn.
      scale=ACTION_SCALE,
      use_default_offset=True,
    )
  }

  # --- Commands: what we ask him to do ---
  commands = {
    "speed": SpeedCommandCfg(
    resampling_time_range=(3.0, 8.0),
    forward=(-0.3, 0.3),
    sideways=(-0.15, 0.15),   # + is left
    turn=(-1.0, 1.0),         # + is left
    keyboard=play,            # random commands in training, arrow keys in play
  )
  }

  # --- Rewards: total = sum of weight * term ---
  rewards = {
    "track_speed": RewardTermCfg(
      func=my_rewards.track_speed, weight=2.0, params={"std": 0.2}
    ),
    "upright": RewardTermCfg(
      func=my_rewards.upright, weight=1.0, params={"std": 0.45}
    ),
    "track_turn_rate": RewardTermCfg(
      func = my_rewards.track_turn_rate, weight = 1.0, params = {"std": 0.5}
    ),
    "feet_slip": RewardTermCfg(
      func = my_rewards.feet_slip, weight= -0.1
    ),
    "feet_lift": RewardTermCfg(
      func = my_rewards.feet_lift, weight = 0.5, params = {"target":0.025}
    ),
    "stay_near_home": RewardTermCfg(
      func=my_rewards.stay_near_home, weight=0.3, params={"std": 0.3}
    ),
    # Keep this small at first: if penalties outweigh rewards, he learns to fall over early.
    "smooth_actions": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
    "joint_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
    # TODO: add the terms you write in rewards.py.
  }

  # --- Terminations: when an episode ends ---
  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(70)}
    ),
  }

  # --- Events: resets and randomisation ---
  events = {
    "reset_body": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={"pose_range": {"yaw": (-math.pi, math.pi)}, "velocity_range": {}},
    ),
    "reset_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={"position_range": (-0.05, 0.05), "velocity_range": (0.0, 0.0)},
    ),
    # TODO: once he walks, add pushes, then random friction and mass.
  }

  return ManagerBasedRlEnvCfg(
    scene=scene,
    observations=observations,
    actions=actions,
    commands=commands,
    rewards=rewards,
    terminations=terminations,
    events=events,
    sim=SimulationCfg(
      nconmax=50,
      njmax=300,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
    ),
    decimation=4,  # 4 physics steps of 5 ms per action = 50 actions a second.
    episode_length_s=1e9 if play else 20.0,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base_link",
      distance=1.0,
      elevation=-10.0,
    ),
  )
