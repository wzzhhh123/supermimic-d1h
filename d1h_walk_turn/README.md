# D1H 前进转弯

在平地仿真中训练一个根据指令调节前进速度和转向速度的 D1H 策略。使用 mjlab 的速度跟踪环境和 RSL-RL PPO。网络调整腿部关节目标，并对差速模型给出的左右轮速度目标做补偿。轮和腿的力矩上限为 20 和 80 N·m。

三组均从头训练 500 次，使用同一个随机种子和 768 个并行环境。训练会同时采样正负角速度，分别对应左转和右转。

| 组别 | 前进速度 m/s | 角速度绝对值 rad/s |
| --- | ---: | ---: |
| 固定 `fixed` | 1.0 | 3.0 |
| 近范围 `nearby` | 0.9–1.1 | 2.7–3.3 |
| 宽范围 `wide` | 0.7–1.3 | 2.2–3.8 |

## 实测结果

建议用近范围组执行 1 m/s、±3 rad/s 和附近的指令。中心点左转实测均值为 1.02 m/s、+3.09 rad/s，右转为 1.01 m/s、−3.11 rad/s。

| 组别 | 中心指令达标时间占比 | 全部指令达标时间占比 | 完成 8 秒 |
| --- | ---: | ---: | ---: |
| 固定 | 91.8% | 13.1% | 24/168 |
| 近范围 | 98.1% | 76.6% | 156/168 |
| 宽范围 | 0.0% | 8.2% | 166/168 |

近范围组在自身训练区间的 10 个指令下，120/120 次完成 8 秒，达标时间占比为 93.5%。它在 0.7 m/s、−2.2 rad/s 的 12 次测试中均提前终止。宽范围组完成了 166 次，但中心指令下实测角速度只有 +2.02 和 −2.42 rad/s。

- 回放 [近范围组](../videos/02_walk_turn/nearby_recommended.mp4)、[附近两组指令](../videos/02_walk_turn/nearby_commands.mp4)、[固定组](../videos/02_walk_turn/fixed.mp4)、[宽范围组](../videos/02_walk_turn/wide.mp4)。
- 查看[完整速度数据](runs/20261211-142942/evaluation/velocities.csv)和[推荐模型](runs/20261211-142942/nearby/model_499.pt)。

## 复现

在项目根目录执行。训练和评估使用 CUDA，视频可在 macOS 用 MuJoCo 和 FFmpeg 渲染。

```bash
uv sync --project supermimic --locked --no-dev
for preset in fixed nearby wide; do
  supermimic/.venv/bin/python d1h_walk_turn/train.py "$preset" \
    --iterations 500 --num-envs 768 --output "d1h_walk_turn/runs/reproduction/$preset"
done
supermimic/.venv/bin/python d1h_walk_turn/evaluate.py d1h_walk_turn/runs/reproduction
supermimic/.venv/bin/mjpython d1h_walk_turn/render.py \
  d1h_walk_turn/runs/reproduction/evaluation nearby d1h_walk_turn/videos/reproduction.mp4
```

评估共 14 个指令，每个重复 12 次。每次持续 8 秒。速度均值和绝对误差按 2 秒热身后的有效仿真步统计。达标指同一时刻前进速度误差不超过 0.15 m/s，且转向速度误差不超过 0.35 rad/s。摔倒后剩余的时间视为未达标。模型文件 `model_499.pt` 使用从 0 开始的迭代编号，对应第 500 次更新。
