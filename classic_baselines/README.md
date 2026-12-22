# Do we need deep spatiotemporal models for traffic forecasting?

Code for the paper draft "Do We Need Deep Spatiotemporal Models for Traffic
Forecasting? A Study of Linear and Gradient-Boosting Baselines".

The main study (ridge regression, gradient boosting, persistence, historical
average) runs on a **CPU only**, with no GPU and no downloaded models.
The deep baselines (LSTM, graph recurrent net) are optional (`--with_deep`).

## What is here

| File | Purpose |
|---|---|
| `cl/features.py` | feature groups: own lags, calendar, neighbour average |
| `cl/linear.py` | ridge regression via accumulated normal equations |
| `cl/gbm.py` | one gradient-boosting model per horizon step (LightGBM or scikit-learn) |
| `cl/metrics.py` | metrics, persistence and historical-average baselines |
| `cl/deep.py`, `cl/models.py` | optional LSTM and graph recurrent baselines (torch) |
| `run_study.py` | all experiments, resumable |
| `analyze.py` | tables and figures |
| `make_synthetic_data.py` | fake data for a smoke test |

## Setup

```
pip install -r requirements.txt
```
Put `PEMS04.npz` and `PEMS08.npz` in `data/` (key `data`, shape
(time, nodes, features); channel 0 = flow). Optional: `PEMS03.npz`, `PEMS07.npz`.

## Step 0: smoke test (about 2-3 minutes, no real data)

```
python make_synthetic_data.py
python run_study.py --smoke
python analyze.py --in results/smoke.jsonl --tag smoke
```
Numbers are meaningless; the point is to check that everything runs.

## Step 1: fix your choices BEFORE running (write them in the paper)

Feature presets, history budgets (`--history_days`), seeds, the data-efficiency
threshold (`analyze.py --eps`, default 5%), and how much tuning each model
family receives. Do not change them after seeing test results.

## Step 2: run

```
python run_study.py --datasets PEMS04,PEMS08            # CPU-only study
python run_study.py --datasets PEMS04,PEMS08 --with_deep   # adds LSTM / graph net
python analyze.py
```
`run_study.py` appends to `results/results.jsonl` and skips finished work, so
just re-run after an interruption. Use `--experiments main` first for the quick
version; the others are `history`, `features`, `lookback`. To save time:
`--max_rows 150000`, `--seeds 0,1`, `--eval_stride 12`, `--gbm_estimators 200`.
Time one run first; the 288-lag gradient-boosting models are the slowest of the
CPU part. The deep models are slow on CPU (`--deep_steps`, `--deep_d` control
cost); they run much faster on a GPU.

## Protocol (state this in the paper)

* Chronological split 60/20/20; horizon 12 steps; all models share the same
  test windows (forecast origin = last of 12 input steps) and are scored in
  original units on all nodes, forecasts clipped at zero.
* Every node is normalised with the mean/std of the TRAINING budget; all models
  share parameters across nodes (rows = window x node).
* Features: own lags (L = 12, 36, 144, 288); calendar (sine/cosine of time of
  day, two harmonics, plus day-of-week one-hot); neighbour (mean of the 8 most
  correlated nodes, last 12 steps; correlation from the training budget only).
  Features use only past data: checked by a test that altering future values
  leaves the features unchanged.
* Ridge: closed form; the penalty is chosen on the validation split. Gradient
  boosting: one model per horizon step, L1 objective, early stopping on a
  validation sample, predicts the residual w.r.t. the last observed value;
  trained on a random subsample of at most `--max_rows` rows.
* Data efficiency: train on the MOST RECENT x days of the training split; for
  lookbacks longer than the budget allows, the task is skipped.
* Deterministic models (persistence, historical average, ridge) are run once;
  gradient boosting and deep models use all seeds. Report this in the paper.
* Cost: wall-clock training time and inference time per 1000 node-windows are
  recorded on whatever machine you run on; state the hardware.

## Known limitations

* The optional deep baselines are small and lightly tuned. A fair comparison
  needs a comparable tuning budget for both families; document what each got.
* PEMS data contain zeros that can mark missing readings; no special handling.
* Flow channel and 5-minute sensor-network data only.
* The neighbour feature is a simple spatial signal, not a full graph model.
* Tested here: everything in the CPU pipeline (end to end on synthetic data,
  with scikit-learn's boosting backend, because LightGBM was not installed in
  that environment), feature alignment and absence of future leakage. NOT run
  here: the torch deep baselines (`cl/deep.py`, no torch available) and the
  LightGBM backend. If either fails, send me the error.
