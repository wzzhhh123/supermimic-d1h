"""Generate a 50 Hz D1H vertical-jump reference using MuJoCo FK."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROBOT_XML = (
  REPO.parent
  / "mjlab_research/src/mjlab/asset_zoo/robots"
  / "direct_drive_d1h/xmls/d1h.xml"
)
FPS = 50
STAND = np.array([0.0, 0.8, -1.5, 0.0] * 2)
JOINT_NAMES = tuple(
  f"{side}_{joint}_joint"
  for side in ("FL", "FR")
  for joint in ("hip", "thigh", "calf", "foot")
)
WHEELS = ("FL_foot_collision", "FR_foot_collision")
ROOT = "base_link"
TAKEOFF = 0.90
FLIGHT = 0.46
CROUCH_END = 0.765
DURATION = 2 * TAKEOFF + FLIGHT


def quintic(time, duration, start, end, end_vel=0.0, end_acc=0.0):
  fraction = np.clip(time / duration, 0.0, 1.0)
  delta = end - start
  slope = end_vel * duration
  curvature = end_acc * duration**2
  return start + fraction**3 * (
    10 * delta
    - 4 * slope
    + 0.5 * curvature
    + fraction * (
      -15 * delta + 7 * slope - curvature
      + fraction * (6 * delta - 3 * slope + 0.5 * curvature)
    )
  )


class JumpReference:
  def __init__(self, model):
    self.model = model
    self.data = mujoco.MjData(model)
    self.gravity = -model.opt.gravity[2]
    self.radius = model.geom(WHEELS[0]).size[0]
    self.data.qpos[2] = 0.0
    self.data.qpos[7:] = STAND
    mujoco.mj_kinematics(model, self.data)
    wheel = self.data.geom(WHEELS[0]).xpos
    self.wheel_x = float(wheel[0])
    self.stand_height = self.radius - wheel[2]
    self.stand_com_x = self.grounded_pose(self.stand_height)[1][0]
    self.crouch_height = 0.285
    self.launch_height = 0.46
    self.launch_com_z = self.grounded_pose(self.launch_height)[1][2]
    self.launch_com_vel = self.gravity * FLIGHT / 2
    epsilon = 1e-4
    higher = self.grounded_pose(self.launch_height + epsilon)[1][2]
    lower = self.grounded_pose(self.launch_height - epsilon)[1][2]
    com_slope = (higher - lower) / (2 * epsilon)
    com_curvature = (higher - 2 * self.launch_com_z + lower) / epsilon**2
    self.launch_vel = self.launch_com_vel / com_slope
    self.launch_acc = (self.gravity - com_curvature * self.launch_vel**2) / com_slope

  def grounded_pose(self, height):
    """Solve symmetric sagittal IK for a wheel center at (wheel_x, radius)."""
    model, data = self.model, self.data
    data.qpos[:] = (0.0, 0.0, height, 1.0, 0.0, 0.0, 0.0, *STAND)
    goal = np.array([self.wheel_x, self.radius])
    jacobian = np.empty((3, model.nv))
    wheel_id = model.geom(WHEELS[0]).id
    for _ in range(12):
      mujoco.mj_kinematics(model, data)
      mujoco.mj_comPos(model, data)
      error = goal - data.geom_xpos[wheel_id, [0, 2]]
      if np.linalg.norm(error) < 1e-11:
        break
      mujoco.mj_jacGeom(model, data, jacobian, None, wheel_id)
      delta = np.linalg.solve(jacobian[np.ix_([0, 2], [7, 8])], error)
      data.qpos[[8, 9]] += delta
      data.qpos[[12, 13]] = data.qpos[[8, 9]]
    else:
      raise ValueError(f"D1H support pose is unreachable at z={height:.3f} m")
    return data.qpos.copy(), data.body(ROOT).subtree_com.copy()

  def pose(self, time):
    """Join rolling support to a ballistic COM arc with continuous velocities."""
    stance_t = min(time, DURATION - time)
    if stance_t <= TAKEOFF:
      if stance_t <= CROUCH_END:
        height = quintic(
          stance_t - 0.31, CROUCH_END - 0.31, self.stand_height, self.crouch_height
        )
      else:
        height = quintic(
          stance_t - CROUCH_END,
          TAKEOFF - CROUCH_END,
          self.crouch_height,
          self.launch_height,
          self.launch_vel,
          self.launch_acc,
        )
      target_com_z = None
    else:
      airborne_t = time - TAKEOFF
      settle = 0.052
      phase = min((stance_t - TAKEOFF) / settle, 1.0)
      height = self.launch_height + self.launch_vel * settle * (
        phase - phase**3 + 0.5 * phase**4
      )
      target_com_z = (
        self.launch_com_z
        + self.launch_com_vel * airborne_t
        - 0.5 * self.gravity * airborne_t**2
      )
    qpos, com = self.grounded_pose(height)
    qpos[0] = self.stand_com_x - com[0]
    if target_com_z is not None:
      qpos[2] += target_com_z - com[2]
    qpos[[10, 14]] = STAND[1:3].sum() - qpos[8:10].sum() + qpos[0] / self.radius
    return qpos


def generate(output):
  spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
  spec.worldbody.add_geom(
    name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01)
  )
  model = spec.compile()
  joint_names = tuple(model.joint(joint_id).name for joint_id in range(1, model.njnt))
  if joint_names != JOINT_NAMES or model.nq != 15 or model.nv != 14:
    raise ValueError("D1H MJCF no longer has the expected free root and joint order")
  reference = JumpReference(model)
  data = mujoco.MjData(model)
  frames = np.arange(round(DURATION * FPS) + 1) / FPS
  qpos = np.stack([reference.pose(time) for time in frames])
  qvel = np.empty((len(frames), model.nv))
  body_pos = np.empty((len(frames), model.nbody - 1, 3))
  body_quat = np.empty((len(frames), model.nbody - 1, 4))
  body_lin_vel = np.empty_like(body_pos)
  body_ang_vel = np.empty_like(body_pos)
  clearance = np.empty((len(frames), len(WHEELS)))
  jac_pos = np.empty((3, model.nv))
  jac_rot = np.empty_like(jac_pos)
  for index, time in enumerate(frames):
    epsilon = 1e-5
    mujoco.mj_differentiatePos(
      model,
      qvel[index],
      2 * epsilon,
      reference.pose(time - epsilon),
      reference.pose(time + epsilon),
    )
    data.qpos[:] = qpos[index]
    data.qvel[:] = qvel[index]
    mujoco.mj_forward(model, data)
    body_pos[index] = data.xpos[1:]
    body_quat[index] = data.xquat[1:]
    for body_id in range(1, model.nbody):
      mujoco.mj_jacBody(model, data, jac_pos, jac_rot, body_id)
      body_lin_vel[index, body_id - 1] = jac_pos @ data.qvel
      body_ang_vel[index, body_id - 1] = jac_rot @ data.qvel
    clearance[index] = [data.geom(name).xpos[2] - reference.radius for name in WHEELS]
    for contact in data.contact:
      names = {model.geom(contact.geom1).name, model.geom(contact.geom2).name}
      if not ("ground" in names and names.intersection(WHEELS)):
        raise ValueError(f"Unexpected D1H collision at {time:.2f} s: {sorted(names)}")

  support = (frames <= TAKEOFF + 1e-9) | (frames >= TAKEOFF + FLIGHT - 1e-9)
  np.testing.assert_allclose(clearance[support], 0.0, atol=1e-8)
  if clearance[~support].min() <= 0.0 or not 0.72 <= qpos[:, 2].max() <= 0.78:
    raise ValueError("D1H jump failed wheel clearance or base height checks")
  limited = model.jnt_limited[1:].astype(bool)
  low, high = model.jnt_range[1:][limited].T
  if not np.all((qpos[:, 7:][:, limited] >= low) & (qpos[:, 7:][:, limited] <= high)):
    raise ValueError("D1H reference exceeds a joint limit")

  arrays = {
    "root_pos_w": qpos[:, :3],
    "root_quat_w": qpos[:, 3:7],
    "root_lin_vel_w": body_lin_vel[:, model.body(ROOT).id - 1],
    "root_ang_vel_w": body_ang_vel[:, model.body(ROOT).id - 1],
    "joint_pos": qpos[:, 7:],
    "joint_vel": qvel[:, 6:],
    "body_pos_w": body_pos,
    "body_quat_w": body_quat,
    "body_lin_vel_w": body_lin_vel,
    "body_ang_vel_w": body_ang_vel,
  }
  if not all(np.isfinite(values).all() for values in arrays.values()):
    raise ValueError("Non-finite D1H motion data")
  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    output,
    **{key: values.astype(np.float32) for key, values in arrays.items()},
    fps=np.float32(FPS),
    joint_names=np.array(joint_names),
    body_names=np.array(
      [model.body(body_id).name for body_id in range(1, model.nbody)]
    ),
  )
  print(
    f"{output}: {len(frames)} frames @ {FPS} Hz, stand {reference.stand_height:.4f} m, "
    f"base apex {qpos[:, 2].max():.4f} m, peak wheel clearance {clearance.max():.4f} m"
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--output", type=Path, default=REPO / "assets/motions/d1h_jump.npz"
  )
  generate(parser.parse_args().output)
