"""STEP 1: Defining the robot. 3d model, its motors/actuator and its starting pose."""

from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

ROBOT_DIR = Path(__file__).resolve().parents[2] / "Big mike's urdf n meshes"
MIKE_XML = ROBOT_DIR / "mjcf" / "mike.xml"

# Joint target = home pose + ACTION_SCALE * action  [rad]
ACTION_SCALE = 0.25  # TODO: tune. Bigger = larger movements, but jerkier early on.

# Standing pose [rad], copied from the "home" keyframe in mike.xml. Left and right differ
# because the CAD zero pose isn't symmetric; the resulting stance is.
HOME_POSE = {
  "Right_hip_pitch": -0.320711,
  "Right_hip_roll": 0.0,
  "Right_hip_yaw": 0.0,
  "Right_knee": 0.615523,
  "Right_ankle": -0.294811,
  "Right_shoulder_pitch": 0.117811,
  "Right_shoulder_roll": -0.0401895,
  "Right_shoulder_yaw": 0.112948,
  "Right_elbow": -0.621175,
  "Right_wrist": 0.0,
  "Left_hip_pitch": -0.0652045,
  "Left_hip_roll": 0.0,
  "Left_hip_yaw": 0.0,
  "Left_knee": 0.422123,
  "Left_ankle": -0.356918,
  "Left_shoulder_pitch": -0.123316,
  "Left_shoulder_roll": -0.0268961,
  "Left_shoulder_yaw": 0.0869621,
  "Left_elbow": -0.484985,
  "Left_wrist": 0.0,
}


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(MIKE_XML))
  spec.meshdir = str(ROBOT_DIR / "meshes")
  return spec


def mike_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=get_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.1691), joint_pos=HOME_POSE),
    articulation=EntityArticulationInfoCfg(
      # Motor gains and force limits come from mike.xml.
      # TODO: they are estimates. Put your real motor specs in mike.xml.
      actuators=(XmlActuatorCfg(target_names_expr=(".*",)),),
      soft_joint_pos_limit_factor=0.9,
    ),
  )
