# D1H 原地跳跃训练指南

## RTX 4070 8 GB（Linux / WSL2）

把 `supermimic/` 和 `mjlab_research/` 并排复制到训练机。`supermimic/pyproject.toml` 会从 `../mjlab_research` 安装 mjlab，不需要 `ddt_ros2_control/`。确保 `nvidia-smi` 能看到显卡；首次安装需联网，装好后可离线训练和回放。

```bash
cd /path/to/supermimic
uv python install 3.13
uv sync --locked
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled
uv run python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'

# 先验证仿真、加载器和显存
uv run pytest -q tests/test_d1h_jump.py
uv run src/supermimic/scripts/train.py SuperMimic-Jump-D1H \
  --num-envs 128 --runner.max-iterations 100 --runner.save-interval 50

# 正式训练：默认 1024 个环境、512 样本训练批次
uv run src/supermimic/scripts/train.py SuperMimic-Jump-D1H \
  --runner.max-iterations 20000 --runner.save-interval 500
```

显存不足时，正式训练也可加 `--num-envs 512 --runner.wm.batch-size 256`。`nvidia-smi` 可观察实际峰值；这里的预设不是 8 GB 实测结果。默认用本地 `assets/motions/d1h_jump.npz`，换参考时用 `--motion-file /path/to/clip.npz`，回放时也传同一个文件。

回放最近一次本地训练的 checkpoint（不需要 W&B），用终端显示的 Viser 地址打开浏览器：

```bash
CHECKPOINT_DIR=$(dirname "$(find logs/SuperMimic-Jump-D1H -name actor.pt | sort | tail -n 1)")
uv run src/supermimic/scripts/play.py SuperMimic-Jump-D1H \
  --checkpoint-dir "$CHECKPOINT_DIR" --device cuda:0 --viewer viser
```

如果改用在线 W&B 日志，可用 `--wandb-path ENTITY/PROJECT/RUN_ID` 替代 `--checkpoint-dir`；D1H 的默认动作仍读本地文件。

## 动作与验证范围

- 参考动作：50 Hz、114 帧、2.26 秒；站立机身高约 0.456 m，最高约 0.733 m，轮底最大离地约 0.200 m。支撑段用 MuJoCo FK/IK 保持双轮接地，腾空段质心按重力做抛物线，落地后屈腿缓冲。
- `.npz` 的 8 个必需字段为 `fps`、`joint_names`、`joint_pos`、`joint_vel`、`root_pos_w`、`root_quat_w`、`root_lin_vel_w`、`root_ang_vel_w`。状态数组为 `float32`，四元数为 `wxyz`。文件还附带 13 个连杆的 FK 位姿、速度与名称用于校验；训练不读取这些附加字段，而是在线计算。
- 这是**运动学参考，不是真机可执行轨迹**：地面反力简化估算中，起跳峰值膝关节需求会超过 80 N·m。仿真保留官方 ROS 控制器的力矩上限（腿 80、轮 20 N·m），策略应在力矩限制下尽量跟踪，而非假设能逐帧精确复现。不用于真机直接回放。
- 已在本机用 MuJoCo 验证文件与 FK；完整 mjlab / CUDA 训练、回放和收敛尚未在 RTX 4070 上验证。

重生成参考：`uv run python scripts/generate_d1h_jump_motion.py`。脚本也可以单独用装有 `mujoco` 和 `numpy` 的 Python 运行。

## 变更文件

| 文件 | 改动 |
| --- | --- |
| `mjlab_research/src/mjlab/asset_zoo/robots/direct_drive_d1h/{__init__.py,d1h_constants.py}` | D1H 资产路径、初始姿态、关节执行器配置 |
| 同目录 `xmls/d1h.xml`、`xmls/assets/*.STL`（11 个） | 官方 MJCF 和网格；修正默认类、连续轮、轮地摩擦、IMU 命名和力矩限制 |
| `supermimic/scripts/generate_d1h_jump_motion.py`、`supermimic/assets/motions/d1h_jump.npz` | 生成脚本与可直接训练的本地参考 |
| `supermimic/src/supermimic/tasks/{__init__.py,env_cfgs.py}` | 注册新任务，复用 GenCoord 和现有运动追踪目标，不改 G1 配置 |
| `supermimic/src/supermimic/scripts/{train.py,play.py}`、`supermimic/src/supermimic/runners/supermimic_runner.py` | 8 GB 训练预设、本地 checkpoint 保存及离线回放 |
| `supermimic/tests/test_d1h_jump.py`、`D1H_JUMP_GUIDE.md` | 资产、加载器、FK 回归检查及本指南 |

资产来自 Direct Drive Tech 的 `DDTRobot/ddt_ros2_control`（本地基准提交 `beb05df`）下的 `urdfs/d1h_description/`。如果要对外分发复制后的资产，请先向原作者确认授权；上游检出的目录未附独立资产许可证。
