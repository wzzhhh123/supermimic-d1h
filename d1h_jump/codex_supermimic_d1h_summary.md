已接入 `SuperMimic-Jump-D1H`，复用 GenCoord 运动追踪。默认使用 **1024 个并行环境**和本地参考动作；`supermimic/` 与 `mjlab_research/` 并排复制即可，不需要复制 `ddt_ros2_control/`，也不需要下载 W&B 动作制品。

- **参考动作**：已生成 `supermimic/assets/motions/d1h_jump.npz`。共 114 帧、50 Hz，机身峰值 **0.7332 m**，轮底最大离地 **0.2003 m**。
- **已验证**：全部新增和修改的 Python 文件通过 `py_compile`；逐帧验证了 NPZ 字段、类型、形状和有限值，mjlab 的 `MotionLoader` 与 FK 输出和 MuJoCo 一致。完整 `pytest` 和 CUDA 训练、回放未能在本机运行：缺少 Python 3.13，下载也受网络限制。
- **力矩限制**：这是运动学训练参考。简化逆动力学估算显示，起跳时精确跟踪所需的膝关节峰值力矩会超过 80 N·m。仿真保留该上限，不应将参考直接回放到真机。

在 RTX 4070 上建议先跑 **128 环境、100 次迭代**的冒烟测试，再用默认 1024 环境正式训练。完整命令、离线回放方式和变更清单见 `D1H_JUMP_GUIDE.md`。