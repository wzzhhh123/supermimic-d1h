# 10 cm 台阶稳速续训

从原来能登上 10 cm 直角台阶的 PPO 模型加载 actor 和 critic。新的训练增加了速度超调代价，以及落台后的俯仰、横滚和机身高度代价。轮速控制在两只轮子登上台面后平滑退出蹬伸参考，并根据实际前进速度逐步收回轮速目标。

## 对比方法

保持相同的 10 cm 台阶和 0.32、0.40、0.48 m/s 三档指令，每档分两个随机种子测试，每个种子 16 次。完整通过仍要求双轮上台，越过离台阶边缘 0.74 m 的位置，并保持平衡到 7.2 秒结束。

越障峰值取机身距台阶边缘 0.45 m 以内的最大实测速。落台指标从双轮首次都接触台面且机身已前进到距边缘 0.17 m 以外开始。回稳时间是首次能连续 0.6 秒同时保持速度误差在 0.10 m/s 以内、机身倾角在 9° 以内的起点。

## 训练版本

- `slower` 在接近、越障和落台三段都控制超速，落台后平滑减弱动作参考。
- `landing` 保留原起跳轮速参考，从落台时开始柔和收速。
- `controlled` 是较早尝试的全程限速参数。第 201 次迭代测试 0/48，在第 230 次迭代后停止。

## 最终结果

| 版本 | 0.32 m/s | 0.40 m/s | 0.48 m/s |
| --- | ---: | ---: | ---: |
| 原模型 | 32/32 | 32/32 | 32/32 |
| 全程稳速 | 32/32 | 32/32 | 32/32 |
| 落台开始收速 | 32/32 | 32/32 | 32/32 |

下表列出 0.40 m/s 指令两批测试的中位数范围。

| 版本 | 越障峰值 m/s | 落台首秒峰值 m/s | 首秒速度均方根误差 m/s | 首秒倾角均方根 ° | 回稳时间 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原模型 | 1.37–1.40 | 1.38–1.41 | 0.79–0.81 | 11.2 | 0.98–1.06 |
| 全程稳速 | 0.79–0.80 | 0.50–0.53 | 0.03 | 6.5 | 0.16 |
| 落台开始收速 | 1.12 | 0.53–0.54 | 0.06 | 6.9–7.0 | 0.24 |

推荐全程稳速组。代表回放的最后 2 秒实测为 0.40–0.41 m/s。越障时还有短暂蹬伸加速，落台后很快恢复前进。

- [平稳上台阶回放](../../../videos/03_step_10cm/04_smooth_step10.mp4) · [模型](slower/step/model_499.pt) · [运行参数](slower_reference.json)
- [同种子对照](baseline/evaluation/step.csv) · [稳速组评估](slower/evaluation/step.csv) · [稳速组独立复测](slower-holdout/evaluation/step.csv)

## 复现

在项目根目录运行。评估需要对应模型和同名参考参数。

```bash
RUN=d1h_obstacles/runs/step10-smooth
supermimic/.venv/bin/python -m d1h_obstacles.train step --size 0.10 \
  --hop-reference "$RUN/slower_reference.json" \
  --init-checkpoint d1h_obstacles/runs/step10-20261211-151244/hop/step/model_499.pt \
  --iterations 500 --num-envs 768 --output "$RUN/reproduction/step"
supermimic/.venv/bin/python -m d1h_obstacles.evaluate "$RUN/slower" \
  --task step --size 0.10 --hop-reference "$RUN/slower_reference.json"
```
