# D1H 上 10 cm 直角台阶

沿用 2.5 cm 台阶策略作为基线。评估让机器人从台阶前接近，每档速度指令测试 16 次，单次 7.2 秒。成功要求双轮到达台面，机身保持平衡并越过台阶边缘后 0.74 m，随后稳定到测试结束。

三次续训都从旧模型初始化 actor 和 critic，各训练 500 次 PPO 更新。

- `adapted` 在 10 cm 台阶上增加抬轮高度和越过台阶边缘的奖励。
- `lift` 增加底盘触台惩罚，部分训练回合从近台阶或单轮已上台时开始，用于练习接续动作。
- `hop` 使用在同一 MuJoCo 模型中优化得到的蹲低、蹬伸和落台关节参考，策略学习腿部与轮速修正。参考从距台阶边缘约 37 cm 处触发。

## 结果

| 策略 | 0.32 m/s | 0.40 m/s | 0.48 m/s | 成功合计 |
| --- | ---: | ---: | ---: | ---: |
| 旧 2.5 cm 策略 | 0/16 | 0/16 | 0/16 | 0/48 |
| 增加抬轮奖励 | 0/16 | 0/16 | 0/16 | 0/48 |
| 单轮起步练习与触台惩罚 | 0/16 | 0/16 | 0/16 | 0/48 |
| 蹬伸参考 + PPO，500 次 | 32/32 | 32/32 | 32/32 | 96/96 |

蹬伸策略使用两套评估种子，每套每档 16 次。按档统计的越障阶段峰值速度中位数约为 1.37–1.50 m/s。0.40 m/s 指令的代表性回放中，接近阶段平均实际速度约 0.49 m/s，蹬伸峰值约 1.37 m/s，双轮最低点同时升至离地约 13.1 cm。

- [蹬伸上台阶回放](../../../videos/03_step_10cm/03_hop.mp4) · [旧模型回放](../../../videos/03_step_10cm/01_baseline.mp4) · [仅增加抬轮奖励的回放](../../../videos/03_step_10cm/02_adapted.mp4)
- [最终模型](hop/step/model_499.pt) · [蹬伸参考](hop_reference.json) · [评估 1](hop/evaluation/step.csv) · [评估 2](hop-holdout/evaluation/step.csv)

## 复现

从项目根目录运行。蹬伸参考位于本实验的 `hop_reference.json`，训练和回放测试使用同一份。

```bash
RUN=d1h_obstacles/runs/step10-20261211-151244
supermimic/.venv/bin/python -m d1h_obstacles.train step --size 0.10 \
  --hop-reference "$RUN/hop_reference.json" \
  --init-checkpoint d1h_obstacles/runs/20261211-150011/step/model_499.pt \
  --output "$RUN/reproduction/step"
supermimic/.venv/bin/python -m d1h_obstacles.evaluate "$RUN/hop" \
  --task step --size 0.10 --hop-reference "$RUN/hop_reference.json"
supermimic/.venv/bin/mjpython -m d1h_obstacles.render step \
  "$RUN/hop/evaluation/step.npz" "$RUN/videos/hop.mp4"
```
