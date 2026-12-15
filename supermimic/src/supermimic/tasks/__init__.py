"""Register SuperMimic tasks."""

from mjlab.tasks.registry import list_tasks, load_rl_cfg, register_mjlab_task

from .env_cfgs import d1h_jump_env_cfg, gencoord_env_cfg, maxcoord_env_cfg

# We reuse the RL config from the base tracking task
BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"
D1H_JUMP_TASK_ID = "SuperMimic-Jump-D1H"

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-G1",
    env_cfg=gencoord_env_cfg(),
    play_env_cfg=gencoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

if D1H_JUMP_TASK_ID not in list_tasks():
  register_mjlab_task(
    task_id=D1H_JUMP_TASK_ID,
    env_cfg=d1h_jump_env_cfg(),
    play_env_cfg=d1h_jump_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )

try:
  register_mjlab_task(
    task_id="SuperMimic-MaxCoord-G1",
    env_cfg=maxcoord_env_cfg(),
    play_env_cfg=maxcoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass
