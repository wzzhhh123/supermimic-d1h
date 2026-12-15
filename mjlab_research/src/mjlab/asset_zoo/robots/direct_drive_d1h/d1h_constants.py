"""D1H asset and position control configuration for jump tracking."""

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

D1H_XML = Path(__file__).resolve().parent / "xmls" / "d1h.xml"
D1H_ROOT_BODY = "base_link"
D1H_WHEEL_GEOMS = r"F[LR]_foot_collision"
D1H_BODY_NAMES = (D1H_ROOT_BODY,) + tuple(
  f"{side}_{link}"
  for side in ("FL", "FR")
  for link in ("hip", "thigh", "calf", "foot")
)
D1H_ACTION_SCALE = {r"F[LR]_(hip|thigh|calf)_joint": 0.5, r"F[LR]_foot_joint": 0.5}


def get_spec() -> mujoco.MjSpec:
  """Load the official geometry without the standalone XML torque actuators."""
  spec = mujoco.MjSpec.from_file(str(D1H_XML))
  for motor in spec.actuators:
    spec.delete(motor)
  return spec


def get_d1h_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=get_spec,
    sort_actuators=True,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 0.45624),
      joint_pos={
        r"F[LR]_(hip|foot)_joint": 0.0,
        r"F[LR]_thigh_joint": 0.8,
        r"F[LR]_calf_joint": -1.5,
      },
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        BuiltinPositionActuatorCfg(
          target_names_expr=(r"F[LR]_(hip|thigh|calf)_joint",),
          stiffness=160.0,
          damping=6.0,
          effort_limit=80.0,
        ),
        BuiltinPositionActuatorCfg(
          target_names_expr=(r"F[LR]_foot_joint",),
          stiffness=10.0,
          damping=0.6,
          effort_limit=20.0,
        ),
      ),
      soft_joint_pos_limit_factor=0.9,
    ),
  )
