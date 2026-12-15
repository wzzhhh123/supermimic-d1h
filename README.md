# SuperMimic D1H 轮足机器人强化学习实验

基于 [SuperMimic](https://github.com/HybridRobotics/supermimic)、[mjlab](https://github.com/HybridRobotics/mjlab_research) 和 [DDT D1H](https://github.com/DDTRobot/ddt_ros2_control) 开展的轮足机器人仿真训练实验，包含**原地跳跃**、**前进转弯**、**下蹲过杆**、**10 cm 单级台阶**以及**连续两级 15 cm 踏面台阶**等任务。

## 🎬 视频效果总览（已统一整理在 `videos/`）

所有实验演示视频已按任务顺序集中整理在根目录 [`videos/`](videos/) 下，方便直接查看：

| 任务 | 推荐/核心视频 | 对比与过程视频 | 详细说明 |
| --- | --- | --- | --- |
| **01. 原地跳跃** | [`jump_iter3000.mp4`](videos/01_jump/jump_iter3000.mp4) (3000 iter) | [`jump_iter1000.mp4`](videos/01_jump/jump_iter1000.mp4) · [`jump_iter1500.mp4`](videos/01_jump/jump_iter1500.mp4) | [d1h_jump/README.md](d1h_jump/README.md) |
| **02. 前进与转弯** | [`nearby_recommended.mp4`](videos/02_walk_turn/nearby_recommended.mp4) (近范围推荐策略) | [`nearby_commands.mp4`](videos/02_walk_turn/nearby_commands.mp4) · [`fixed.mp4`](videos/02_walk_turn/fixed.mp4) · [`wide.mp4`](videos/02_walk_turn/wide.mp4) | [d1h_walk_turn/README.md](d1h_walk_turn/README.md) |
| **03. 低速上台阶与下蹲过杆** | [`step_2.5cm.mp4`](videos/03_obstacles_low_speed/step_2.5cm.mp4) · [`crouch_under_bar_46cm.mp4`](videos/03_obstacles_low_speed/crouch_under_bar_46cm.mp4) | — | [d1h_obstacles/README.md](d1h_obstacles/README.md) |
| **04. 10 cm 直角台阶** | [`04_smooth_step10.mp4`](videos/04_step_10cm/04_smooth_step10.mp4) (平稳上台阶，推荐) · [`03_hop.mp4`](videos/04_step_10cm/03_hop.mp4) (蹬伸上台阶) | [`01_baseline.mp4`](videos/04_step_10cm/01_baseline.mp4) · [`02_adapted.mp4`](videos/04_step_10cm/02_adapted.mp4) | [10 cm 实验](d1h_obstacles/runs/step10-20261211-151244/README.md) · [稳速续训](d1h_obstacles/runs/step10-smooth/README.md) |
| **05. 两级 10 cm 台阶（踏面 15 cm）** | [`03_climb_two_stairs.mp4`](videos/05_two_stairs_15cm/03_climb_two_stairs.mp4) (连续登两级，94/96 通过) | [`01_single_step_model_test.mp4`](videos/05_two_stairs_15cm/01_single_step_model_test.mp4) · [`02_reference_motion.mp4`](videos/05_two_stairs_15cm/02_reference_motion.mp4) | [两级台阶说明](d1h_obstacles/runs/two-stairs-15cm/README.md) |

## 📁 目录结构

```text
.
├── videos/                     # 所有实验演示视频（按任务 01~05 分类）
├── d1h_jump/                   # 实验 1：D1H 原地跳跃（指南、checkpoints）
├── d1h_walk_turn/              # 实验 2：D1H 前进与转向（代码、runs、评估）
├── d1h_obstacles/              # 实验 3~5：过杆、2.5cm/10cm 台阶、两级台阶（代码、runs、评估）
├── run_d1h_walk.py             # D1H 行走演示脚本
├── view_d1h.py                 # D1H MuJoCo 模型查看脚本
├── supermimic/                 # SuperMimic 源码（含 D1H 跳跃任务修改与资产）
├── mjlab_research/             # mjlab 源码（含 direct_drive_d1h 机器人定义）
└── ddt_ros2_control/           # DDT D1H 机器人模型描述（含 MuJoCo XML 修改）
```

## 🚀 环境安装

```bash
uv sync --project supermimic --locked --no-dev
```

各实验的具体训练、评估与视频渲染命令请参考对应目录下的 `README.md`。
