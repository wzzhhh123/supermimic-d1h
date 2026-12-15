"""Regression checks for the D1H tracking scene and bundled reference."""

import mujoco
import numpy as np
import torch
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp import MotionLoader
from mjlab.utils.forward_kinematics import ForwardKinematics

from supermimic.scripts.train import TrainConfig
from supermimic.tasks import D1H_JUMP_TASK_ID


def test_d1h_jump_defaults():
  train = TrainConfig.from_task(D1H_JUMP_TASK_ID)
  play = load_env_cfg(D1H_JUMP_TASK_ID, play=True)
  assert train.num_envs == 1024
  assert train.registry_name is None
  assert train.runner.representation == "gencoord"
  assert play.scene.num_envs == 1
  assert play.commands["motion"].sampling_mode == "start"
  assert all(
    name in load_env_cfg(task).observations
    for task in ("SuperMimic-GenCoord-G1", "SuperMimic-MaxCoord-G1")
    for name in ("actor", "full_state", "goal")
  )


def test_d1h_scene_and_motion_fk():
  cfg = load_env_cfg(D1H_JUMP_TASK_ID, play=True)
  scene = Scene(cfg.scene, "cpu")
  model = scene.compile()
  assert model.nu == 8
  assert model.sensor("robot/imu_ang_vel").dim.item() == 3
  assert model.sensor("robot/imu_lin_vel").dim.item() == 3
  assert len(scene.sensors["wheel_ground_contact"].primary_names) == 2
  joint_ids = model.actuator_trnid[:, 0]
  actuator_joints = tuple(
    model.joint(int(joint_id)).name.split("/")[-1] for joint_id in joint_ids
  )
  assert actuator_joints == tuple(
    f"{side}_{joint}_joint"
    for side in ("FL", "FR")
    for joint in ("hip", "thigh", "calf", "foot")
  )
  np.testing.assert_array_equal(model.jnt_limited[joint_ids], [1, 1, 1, 0] * 2)
  np.testing.assert_array_equal(model.actuator_forcerange[:, 1], [80, 80, 80, 20] * 2)

  entity = scene["robot"]
  motion_cfg = cfg.commands["motion"]
  body_ids = torch.tensor(
    [model.body(f"robot/{name}").id for name in entity.body_names]
  )
  rows = torch.tensor([entity.body_names.index(name) for name in motion_cfg.body_names])
  fk = ForwardKinematics(
    model, body_ids, torch.tensor(model.jnt_qposadr[joint_ids]), rows
  )
  motion = MotionLoader(motion_cfg.motion_file, fk)
  assert motion.fps == round(1 / (cfg.sim.mujoco.timestep * cfg.decimation))
  assert motion.joint_pos.shape == (114, 8)
  assert 0.72 <= motion.root_pos_w[:, 2].max() <= 0.78
  assert torch.isfinite(motion.joint_vel).all()

  with np.load(motion_cfg.motion_file, allow_pickle=False) as clip:
    clip_names = clip["body_names"].tolist()
    columns = [clip_names.index(name) for name in motion_cfg.body_names]
    states = motion.body_state(torch.arange(motion.time_step_total))
    fields = ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
    for actual, key in zip(states, fields, strict=True):
      torch.testing.assert_close(
        actual, torch.from_numpy(clip[key][:, columns]), atol=1e-5, rtol=1e-5
      )

  data = mujoco.MjData(model)
  data.qpos[:] = model.key_qpos[0]
  mujoco.mj_forward(model, data)
  contacts = {
    frozenset((model.geom(contact.geom1).name, model.geom(contact.geom2).name))
    for contact in data.contact
  }
  for wheel in ("FL", "FR"):
    assert frozenset(("terrain", f"robot/{wheel}_foot_collision")) in contacts
