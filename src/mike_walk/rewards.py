"""STEP 4: your reward functions.

Each one takes env and returns one number per robot (shape [num_envs]).
Weights are set in env_cfg.py. Return a positive value here, and use a negative
weight there to make it a penalty.

Shapes: N = number of robots. Write the shape beside each line and use dim to remove
everything except N, because every reward must end as [N].

Useful things to read:
  robot = env.scene["robot"]
  robot.data.root_link_pos_w        body position in the world    [N, 3]
  robot.data.root_link_lin_vel_b    body velocity, robot's frame  [N, 3]
  robot.data.root_link_ang_vel_b    turn rate, robot's frame      [N, 3]
  robot.data.projected_gravity_b    (0, 0, -1) when upright       [N, 3]
  robot.data.joint_pos, .joint_vel                                [N, 20]
  env.command_manager.get_command("speed")   vx, vy, turn rate    [N, 3]
  env.scene["feet_contact"].data.found       > 0 if touching      [N, 2]
  env.scene["feet_contact"].data.current_air_time                 [N, 2]
"""

import torch


def track_speed(env, std: float) -> torch.Tensor:
  """1 when moving at the commanded vx, vy; falls towards 0 as the error grows."""
  command = env.command_manager.get_command("speed")                # [N, 3]
  velocity = env.scene["robot"].data.root_link_lin_vel_b            # [N, 3]
  error = torch.sum((command[:, :2] - velocity[:, :2]) ** 2, dim=1)  # [N]
  return torch.exp(-error / std**2)                                 # [N]  mean square error/l1 loss


def upright(env, std: float) -> torch.Tensor:
  """1 when the body is level."""
  tilt = env.scene["robot"].data.projected_gravity_b[:, :2]         # [N, 2]
  return torch.exp(-torch.sum(tilt**2, dim=1) / std**2)             # [N]

def track_turn_rate(env, std:float) -> torch.Tensor:
  command = env.command_manager.get_command("speed")                # [N, 3]
  angular_vel = env.scene["robot"].data.root_link_ang_vel_b         # [N, 3]
  error = (command[:,2] - angular_vel[:,2]) **2                     # [N]  how would i implement this, should it also be mse
  return torch.exp(-error/std**2)                                   # [N]

def feet_slip(env) -> torch.Tensor:
  foot_vel = env.scene["robot"].data.site_lin_vel_w[:, 1:3, :2]        # [N, 2, 2]
  touching = env.scene["feet_contact"].data.found > 0   # [N, 2]
  speed_sq = torch.sum(foot_vel**2,dim=2)                           # [N, 2]
  
  #feet slip
  return torch.sum(touching * speed_sq,dim=1)                       # [N]


def feet_lift(env, target: float) -> torch.Tensor:
  foot_height = env.scene["robot"].data.site_pos_w[:, 1:3, 2]     # [N, 2]
  in_air = env.scene["feet_contact"].data.found == 0              # [N, 2]
  command = env.command_manager.get_command("speed")                # [N, 3]
  moving = torch.norm(command, dim=1) > 0.05               # [N]
  lift = torch.clamp(foot_height / target, 0.0, 1.0)              # [N, 2], 0 to 1
  return torch.sum(in_air * lift, dim=1) * moving                   # [N]

def stay_near_home(env, std: float) -> torch.Tensor:
  """1 when every joint is at its standing pose; falls towards 0 as they move away."""
  data = env.scene["robot"].data
  error = data.joint_pos - data.default_joint_pos                   # [N, 20]
  mean_error = torch.mean(error**2, dim=1)                          # [N]
  return torch.exp(-mean_error / std**2)                            # [N]


# Add each new reward to the rewards section of env_cfg.py too, or it won't be used.
