# 两级 10 cm 台阶，踏面深 15 cm

两级直角台阶的前缘相隔 15 cm，每级高 10 cm。第一级可落轮的踏面深 15 cm，第二级平台比起始地面高 20 cm。D1H 的轮半径为 8.7 cm，第二级竖面使第一级实际可用的滚行距离更短。

评估从楼梯前约 1 m 起步，0.32、0.40、0.48 m/s 分别测试 16 次。完整通过要求双轮支撑第二级台面，机身向前越过距离第一道边缘 0.80 m 的位置，并保持平衡到 8.4 秒结束。第一级的双轮支撑另行统计。

- [单级模型直接测试](../../../videos/04_two_stairs_15cm/01_single_step_model_test.mp4)
- [优化参考动作回放](../../../videos/04_two_stairs_15cm/02_reference_motion.mp4)。仿真从接近台阶时的状态开始，双轮在中间踏面支撑约 0.10 秒，随后到达第二级。参考峰值速度约 1.18 m/s。

## 再训练后的结果

轨迹跟踪组用同一仿真中的优化轨迹做参考，并在训练时从部分轨迹状态起步。正式评估均从台阶前正常起步。两组测试种子每档各测 16 次。

| 指令速度 | 完整通过 | 通过且双轮都踩过第一级 |
| --- | ---: | ---: |
| 0.32 m/s | 30/32 | 30/32 |
| 0.40 m/s | 32/32 | 32/32 |
| 0.48 m/s | 32/32 | 32/32 |

350 次迭代后的模型通过 94/96 次，其中 94 次双轮都踩过第一级。单级稳速模型直接测试和沿用单级参考续训 500 次均为 0/48。

两级版本上台时有一次明显蹬伸，0.40 m/s 指令下代表性回放峰值约 1.45 m/s。复查代表回放检测到底盘短暂接触第二级。到顶恢复后，回放中距第一道边缘 1.5 m 以外的实测速度平均约 0.40 m/s。

- [模型回放](../../../videos/04_two_stairs_15cm/03_climb_two_stairs.mp4) · [模型](tracking/step/model_349.pt) · [控制参考](tracking_reference.json)
- [评估结果](tracking/evaluation/step.csv) · [独立复测](tracking-holdout/evaluation/step.csv)

## 复现

从项目根目录用现有环境运行。显示两级几何时，传入模拟记录中的踏面深度。

```bash
RUN=d1h_obstacles/runs/two-stairs-15cm
supermimic/.venv/bin/python -m d1h_obstacles.stairs \
  --depth 0.15 --reference "$RUN/tracking_reference.json" \
  --practice-states "$RUN/tracking_states.npz" --iterations 350 \
  --init-checkpoint d1h_obstacles/runs/step10-smooth/slower/step/model_499.pt \
  --output "$RUN/reproduction/step"
supermimic/.venv/bin/python -m d1h_obstacles.evaluate "$RUN/tracking" \
  --checkpoint model_349.pt --task step --size 0.10 --step-depth 0.15 \
  --hop-reference "$RUN/tracking_reference.json"
supermimic/.venv/bin/mjpython -m d1h_obstacles.render step \
  "$RUN/reference_replay.npz" "$RUN/videos/两级台阶参考动作.mp4"
```
