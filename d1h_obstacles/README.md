# D1H 低速上台阶与下蹲过杆

两个策略各用 768 个并行环境和 RSL-RL PPO 训练 500 次迭代，仿真控制频率为 50 Hz。动作输出是腿部关节位置目标和左右轮速度修正量。过杆组在距杆一定距离时应用由 D1H 运动学算出的对称下蹲参考，策略学习腿部和轮速的修正。两个任务都给策略提供仿真里的障碍相对位置。

| 任务 | 训练障碍 | 训练前进速度 | 评估障碍 |
| --- | ---: | ---: | ---: |
| 上单级台阶 | 2.5 cm 高 | 0.32–0.48 m/s | 2、2.5、3 cm 高 |
| 下蹲通过横杆 | 46 cm 净空 | 0.32–0.48 m/s | 44、46、48 cm 净空 |

每个尺寸在 0.32、0.40、0.48 m/s 指令下分别测试 16 次。测试从随机起点、初始姿态和轮地摩擦开始，每次 7.2 秒。上台阶成功要求双轮在台面有支撑、保持平衡，并向前越过离台阶边缘 0.74 m 的位置。过杆成功要求降身、全程无杆接触、通过后在 0.74 m 以外把机身恢复到 42 cm 以上，全程留在测试通道内。

## 500 次迭代后的结果

| 任务 | 障碍尺寸 | 0.32 m/s | 0.40 m/s | 0.48 m/s | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 上台阶 | 2 cm | 16/16 | 16/16 | 16/16 | 48/48 |
| 上台阶 | 2.5 cm | 16/16 | 16/16 | 16/16 | 48/48 |
| 上台阶 | 3 cm | 16/16 | 15/16 | 16/16 | 47/48 |
| 下蹲过杆 | 44 cm | 16/16 | 0/16 | 0/16 | 16/48 |
| 下蹲过杆 | 46 cm | 16/16 | 16/16 | 16/16 | 48/48 |
| 下蹲过杆 | 48 cm | 16/16 | 16/16 | 16/16 | 48/48 |

44 cm 净空下，0.40 和 0.48 m/s 的全部失败均由碰杆判定。46 cm 净空的代表回放中，机身基座高度从 46.5 cm 降到 33.5 cm，通过后恢复至约 46 cm。

- 上台阶 [回放](../videos/03_obstacles_low_speed/step_2.5cm.mp4) · [模型](runs/20261211-150011/step/model_499.pt) · [评估数据](runs/20261211-150011/evaluation/step.csv)
- 下蹲过杆 [回放](../videos/03_obstacles_low_speed/crouch_under_bar_46cm.mp4) · [模型](runs/20261211-150011/bar/model_499.pt) · [评估数据](runs/20261211-150011/evaluation/bar.csv)

更高的台阶使用单独的 [10 cm 台阶实验](runs/step10-20261211-151244/README.md)。
降低冲速并改善落台后前进的结果见 [10 cm 台阶稳速续训](runs/step10-smooth/README.md)。
连续登台见 [两级 10 cm 台阶，踏面深 15 cm](runs/two-stairs-15cm/README.md)。

## 复现

从项目根目录用 CUDA 训练和评估。macOS 上使用 MuJoCo 的 `mjpython` 和 FFmpeg 生成回放。

```bash
uv sync --project supermimic --locked --no-dev
RUN=d1h_obstacles/runs/reproduction
for task in step bar; do
  supermimic/.venv/bin/python -m d1h_obstacles.train "$task" --output "$RUN/$task"
done
supermimic/.venv/bin/python -m d1h_obstacles.evaluate "$RUN"
for task in step bar; do
  supermimic/.venv/bin/mjpython -m d1h_obstacles.render "$task" \
    "$RUN/evaluation/$task.npz" "$RUN/$task.mp4"
done
```
