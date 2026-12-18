# PeakTrellis

**From probabilistic forecasts to verifiable batch-compute schedules.** A frozen time-series model, a trainable graph quantile corrector, joint residual scenarios and a CVaR scheduler with a computable compression bound.

[误差界推导](BOUNDS.md) · [数据、训练与回测](EXPERIMENTS.md) · [逐日结果](evidence/replay) · [独立排程接口](#接入自己的场景)

把 84 个历史负荷场景压成 10 个，算出来的排程会差多少？PeakTrellis 先估计场景替换可能改变的最大峰值，再给压缩方案计算一个误差上界。容差过严时，规划器会自动切回全量场景。

![左侧为不同决策的实际平均峰值，右侧逐日对照压缩目标差距与上界](evidence/decisions.svg)

## 离线试一遍

Python 3.11 或 3.12。安装后无需模型下载、求解器许可证或在线服务。

```bash
python -m pip install ".[test]"
peaktrellis demo --out toy
peaktrellis verify toy/request.json toy/decision.json
peaktrellis audit evidence/replay
```

用浏览器打开 `toy/index.html`。调整保留场景数和允许差距，查看方案切换、逐站点任务、每小时交付量和误差上界。演示采用合成的双峰负荷。`verify` 会重新求解全场景问题，检查决策、逐批交付和实际目标差距。

## 两种误差要分开看

- **场景内优化差距**衡量用少量场景求出的排程，放回原本的场景分布后离最优值有多远。本文的证书只约束这个量。
- **次日实现成本**用次日真实的历史负荷形状对排程计价。未来可能发生历史场景中从未出现过的事件，压缩证书不覆盖预测失准。

457 个完整测试日中，压缩方法相对全量风险目标平均相差 **0.875 个百分点**，事后上界平均为 **1.215 个百分点**。逐日核验无越界。相同预算下，欧氏距离和随机代表日对应的场景内平均差距分别为 1.079 和 1.287 个百分点。压缩方法的次日实现成本与欧氏距离方案之间没有明确的统计优势。

| 排程输入 | 平均实现峰值 / 站点额定值 | 超过额定值的天数 | 选择与求解耗时中位数 |
| --- | ---: | ---: | ---: |
| 均匀任务 | 95.89% | 148 | 无需优化 |
| 冻结 Chronos-2 中位数 | 91.91% | 90 | 14.3 ms |
| 图模型修正中位数 | 91.51% | 81 | 14.4 ms |
| 84 个联合场景，仅优化期望 | **89.93%** | 69 | 79.0 ms |
| 84 个联合场景，加入 CVaR | 90.11% | 75 | 81.2 ms |
| 10 个代表场景，加入 CVaR | 90.59% | 72 | 39.8 ms |
| 事后已知真实负荷 | 89.09% | 52 | 9.0 ms |

耗时不含基础模型推理和数据读取。表中 10 场景一行始终执行压缩方案，方便测量压缩误差。`plan` 则按容差决定是否升级为全量求解。上表也显示，增加风险厌恶在这段样本上没有降低平均实现峰值。

## 算法实现

1. [时间边界](peaktrellis/calendar.py)和[基础模型适配器](peaktrellis/foundation.py)将数据对齐到 UTC 日。在 D−1 日零时预测 D 日，完整标签最多到 D−2 日。先预测 48 小时，再取后 24 小时。
2. [图分位数校正器](peaktrellis/network.py)对已知的 24 小时预测特征做膨胀卷积与跨站点注意力，移动中位数并重新缩放相邻分位间距。训练过程不使用回测集选轮次。
3. [延迟残差库](peaktrellis/residuals.py)在标签到达后保存整天的标准化误差。把同一天、同一时刻的空间关联和日内结构作为整体迁移到当前预测。
4. [场景压缩](peaktrellis/reduction.py)从交付约束推出必要容量下界，构造与峰值损失相关的场景距离。代表日继承被分配样本的概率质量。
5. [稀疏线性规划](peaktrellis/solver.py)提供完整约束、严格筛选和按需补约束三条路径。每个解都检查原始可行性、对偶间隙、互补性、驻点和全量重新计价。
6. [任务分配](peaktrellis/contract.py)把连续功率计划还原为逐批次、逐站点、逐小时的 MWh 矩阵。[规划器](peaktrellis/planner.py)在误差门控之外保留显式求解失败回退。

## 接入自己的场景

`toy/request.json` 是可编辑的完整输入。`days` 的形状是 `[场景, 站点, 24]`，值按各站点额定功率归一化。每个输入场景等概率。`nameplate` 使用 MW，`rack` 和 `ramp` 使用额定功率的比例。任务 `release` 包含起始小时，`due` 不包含截止小时。`energy` 使用 MWh。当前求解器支持释放时间与截止时间均非递减、且均匀排程可行的可分割任务。

```bash
peaktrellis plan toy/request.json --out toy/plan.json
peaktrellis verify toy/request.json toy/plan.json
peaktrellis view toy/request.json --out toy/sweep.html
```

输出的 `route` 可取 `compact`、`full` 或 `fallback`。`fallback` 代表求解器未通过审计而采用已知可行的均匀排程。输入错误直接报错。

## 复现历史研究

```bash
python -m pip install ".[foundation,test]"
peaktrellis fetch
peaktrellis --threads 2 forecast --block 8
peaktrellis train
peaktrellis replay --out runs/history
peaktrellis issue 2020-02-12 --out runs/request.json
python -m pytest -q
```

`fetch` 会下载约 130 MB 小时数据和约 478 MB 的 [Chronos-2](https://huggingface.co/amazon/chronos-2) 权重。校验值和固定版本见[下载清单](peaktrellis/sources.py)。可续跑的缓存与时间防泄漏测试见[实验协议](EXPERIMENTS.md)。

本项目使用六个国家的真实历史负荷形状，按训练期尺度映射到虚构的算力园区。站点容量、计算任务、功率约束和截止时间均为模拟设定，结果不代表电网调度效果或企业成本节省。代码从空目录编写，开发过程有 AI 编程工具辅助。[MIT](LICENSE) 覆盖自编代码，数据和模型保留各自条款。

Open Power System Data. 2020. Data Package Time series. Version 2020-10-06. [https://doi.org/10.25832/time_series/2020-10-06](https://doi.org/10.25832/time_series/2020-10-06). (Primary data from various sources, for a complete list see URL).
