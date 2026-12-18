# Chronological study

## Data and availability

Open Power System Data. 2020. Data Package Time series. Version 2020-10-06. [https://doi.org/10.25832/time_series/2020-10-06](https://doi.org/10.25832/time_series/2020-10-06). (Primary data from various sources, for a complete list see URL).

The input is the [hourly single-index file](https://data.open-power-system-data.org/time_series/2020-10-06) and six columns with the suffix `_load_actual_entsoe_transparency`, in BE, DE, HU, IT, NL, PL order. A UTC day always contains 24 cells per site. The parser rejects non-hourly timestamps, drops the incomplete initial UTC day and starts on 2015-01-02. Missing inputs draw from the same hour of the preceding week, falling back to the previous hour during warm-up. An imputed target day never scores or supplies a calibration label.

| Rows | Period | Role |
| --- | --- | --- |
| 57 days | From 2015-01-02 | Feature history and one-day blackout |
| 1,403 days | Through 2018-12-31 | Supervised fitting |
| 1 day | 2019-01-01 | Embargo so the last fit label is observable |
| 180 days | 2019-01-02 – 2019-06-30 | Rolling residual warm-up |
| 457 complete days | 2019-07-01 – 2020-09-29 | Paired evaluation |
| 1 incomplete day | 2020-09-30 | Excluded from scoring, retained on the calendar |

A day D forecast is issued at 00:00 UTC on D−1. At most D−2 labels may enter. The data snapshot contains historical revisions, not real-time publication vintages. The lag is a research assumption. The [availability ledger](evidence/replay/clock.csv) tracks source-day indices for every issue.

## Forecasts

Each country's measured load is divided by its training-period 99.5th percentile. The inputs are historical shapes. They become the base demand of **synthetic** computing campuses. Neither their scale nor their jobs describe real data centers.

The external prior is [Amazon Chronos-2](https://huggingface.co/amazon/chronos-2), revision `29ec3766d36d6f73f0696f85560a422f50e8498c`. Each issue supplies six series with 28 days of past hourly observations. Inference requests a 48-hour horizon with cross-learning disabled. We retain the last day and rearrange the seven quantiles in ascending order. A batch-isolation check compares the first example alone and inside a multi-day batch. The model's pretraining exposure to this historical source is unknown. Treat this as a retrospective checkpoint experiment. Weekly persistence and ridge do not depend on that checkpoint.

The correction model consumes 42 local features plus seven quantiles, a median deviation from the weekly baseline and a quantile spread. Three gated convolutional blocks at dilations 1, 2 and 4 exchange same-hour site messages using two attention heads. The 40-wide graph model has 53,783 parameters. It initializes with a zero correction. The loss is pinball averaged across seven quantiles, with 30% of spatial-temporal weight concentrated using a softmax of prior medians. All variants train for 16 epochs, seed 5129, AdamW, batch 48, initial learning rate .002, cosine decay and gradient clipping at 1. No test-based early stopping occurs. [Training records](evidence/training).

The `local` control replaces site attention with identity mixing. `flat` keeps graph messages and removes peak emphasis. At issue, a rolling queue consumes signed residuals normalized by one side of the forecast 10–90% interval, with a floor of .012. It retains 84 complete days, rebasing each entire joint residual on the current median and spreads. `transport` reports empirical quantiles of these draws. This procedure offers empirical calibration only.

| Forecast | MAE × 100 | Mean pinball × 100 | Nominal 90% coverage |
| --- | ---: | ---: | ---: |
| Weekly | 3.371 | — | — |
| Ridge | 2.523 | — | — |
| Chronos-2 | 2.300 | 0.714 | 87.69% |
| Local correction | 2.119 | 0.647 | 85.94% |
| Graph, equal weights | **2.095** | 0.646 | 83.39% |
| Graph, peak emphasis | 2.103 | 0.648 | 84.06% |
| Transport | 2.113 | **0.645** | 87.32% |

The graph correction reduces MAE relative to the frozen prior by 0.197 percentage points of the training scale. The 95% interval for the paired change is [−0.346, −0.079] pp. The graph-vs-local interval includes zero. The observed coverage remains below 90% after transport. [Daily forecast scores](evidence/replay/forecasts.csv).

## Decision protocol

Four synthetic equal-energy batches arrive at hours 0, 4, 10 and 16 with deadlines at 6, 12, 18 and 24. The 89 MW total nameplate and .068 uniform utilization imply 145.248 MWh per day. Rack and ramp limits vary by site. The [manifest](evidence/replay/manifest.json) contains all values. The objective mixes 30% expected maximum utilization and 70% CVaR over the worst 20% of scenario probability, plus .04 times mean absolute ramp variation. We solve a shared, nonadaptive plan for all 24 hours.

Each day compares uniform allocation, four deterministic point forecasts, an expectation-only planner, independent marginal shuffling, joint full risk, three 10-representative reductions and a hindsight oracle. The independent control permutes each site-hour separately while preserving all of its original marginal values. The random control chooses distinct representatives uniformly and assigns observations by peak distance. The Euclidean control chooses medoids using mean Euclidean distance. All representatives inherit their clusters' empirical mass.

The *bank gap* is a plan's risk objective on the full 84-scenario bank minus the full optimum. The *realized regret* is its peak plus variation penalty on the historical day minus the hindsight optimum. The latter can favor a worse approximation to the bank. The data contain 5,484 daily decisions, including 457 hindsight solutions and 457 static uniform schedules.

| Paired quantity, first minus second | Change × 100 | Paired 95% interval × 100 |
| --- | ---: | ---: |
| Bank gap, peak compression − Euclidean | −0.204 | [−0.269, −0.138] |
| Bank gap, peak compression − random | −0.412 | [−0.508, −0.323] |
| Realized cost, peak compression − Euclidean | +0.073 | [−0.013, +0.158] |
| Realized cost, peak compression − full risk | +0.471 | [+0.326, +0.618] |
| Realized cost, full risk − shuffled | −0.500 | [−0.640, −0.369] |
| Realized cost, full risk − expectation only | +0.178 | [+0.113, +0.245] |

Intervals resample paired circular blocks of 14 days, 3,000 draws with seed 8021. The 457 scored dates are consecutive. These are descriptive intervals without multiplicity correction. They cover sampling variation across dates for a fixed model fit. All reported solves passed the numerical audit. The largest observed residual was below `9e-9`. [Daily decisions](evidence/replay/decisions.csv) · [Summary](evidence/replay/summary.json).

The public decision CSV contains all 5,484 rows and all 18 columns. Floating-point fields use 13 significant digits (`format(value, ".13g")`) to keep it under 1 MB. The original full-precision run produced the summary and routing tables. Recomputing them from this export preserves all reported counts and the ordering by mean peak, cost, regret and in-bank gap. The largest absolute change over 260 floating-point summary and routing entries was below 8 × 10⁻¹². The audit uses the same tolerances for both formats.

## When is the gate worth using?

The [retrospective routing sweep](evidence/replay/gates.json) reuses each day's two solved plans. It adds compact selection and LP time, plus full LP time on fallback days. These totals estimate solver-side work. They exclude forecasting, parsing, orchestration and the cost of an independent audit. The workstation also ran other CPU workloads. A strict tolerance can waste time because the reduced problem is attempted first.

| Allowed gap | Compact accepted | Largest observed bank gap | Estimated median ms |
| --- | ---: | ---: | ---: |
| 0.25 pp | 46 / 457 | 0.207 pp | 123.0 |
| 0.50 pp | 102 / 457 | 0.460 pp | 121.3 |
| 1.00 pp | 205 / 457 | 0.936 pp | 98.7 |
| 2.00 pp | 368 / 457 | 1.868 pp | 42.7 |
| 5.00 pp | 457 / 457 | 3.496 pp | 39.8 |

Full optimization alone took a median 81.2 ms. If a tight tolerance is required, set `budget` equal to the number of scenarios to skip the compressed solve. If targeting realized average utilization on a comparable workload, test the expectation-only policy before choosing a tail penalty.

## Reproducibility and limitations

Use the [commands on the front page](README.md#复现历史研究) and the [tested environment](evidence/environment.json). `forecast` commits independent blocks of eight issue days. The forecast cache binds to the model revision, features, availability mask and load fingerprint. Training checkpoints bind to the training subset and recipe. Each paired day publishes a checksummed journal record before the CSV export. Point a changed recipe at a new destination. Run `python tools/gates.py` and `python tools/figure.py` to rebuild the retrospective sweep and chart.

[Decision-Focused Scenario Generation and Selection for Efficient and Robust Grid Dispatch](https://arxiv.org/abs/2607.05830) motivates evaluating scenarios by downstream decisions. This repository studies an explicitly bounded peak-loss replacement for divisible computing jobs. It does not model power flows, contingency constraints or electricity-market clearing. The [bound](BOUNDS.md) and its tests are specific to the declared constraints. The experiments support no claim of global priority, production reliability or monetary savings.
