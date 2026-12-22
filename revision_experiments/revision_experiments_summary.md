# Revision experiments: status (experimental side only)

Folder: /workspace/classic_baselines-deliverables/revision_experiments/
The official results/results.jsonl was not modified (204 rows, md5 9ef73923abbd701e81e5d9c1348c4a0c before and after).

## A. Ridge penalty boundary check (supplementary sensitivity check)
Script: ridge_boundary_check.py. Output: ridge_penalty_boundary.json / .md
- Used run_study.run_classic directly, with the official splits, windows and features. The penalty grid was widened to [1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1, 10, 100].
- All 14 dataset/preset combinations (PEMS04 and PEMS08 × 7 ridge presets, full history) reproduced the official validation and test MAE exactly.
- The selected penalty was 1e-8 or 1e-4 in every case. 0.1 was never selected, so the upper end of the official grid was not the optimum.
- Six cases (L12, L12_T, L12_S on both datasets) picked 1e-8, the LOW end of the grid. The validation MAE there is flat: 1e-8 and 1e-6 differ by at most 0.0001.
- Penalties of 1, 10 and 100 make validation MAE clearly worse in every case, so widening the grid upward does not change any official ridge result.

## B. Block bootstrap over test windows
- No model weights or predictions were saved by the official runs, so the models had to be refit.
- Classical refit: classical_predictions_bootstrap.py. Ridge (7 presets), persistence and historical average were refit with the official code path. All 18 reproduced test MAEs match the official values exactly. Predictions: test_predictions_classical_PEMS0{4,8}.npz
- LightGBM refit: lgbm_refit_predictions.py, run with 2 threads. The check is in lgbm_refit_check.jsonl / lgbm_refit_queue.log.
- Bootstrap: block_bootstrap.py. Output: block_bootstrap_results.{json,csv,md}
  - Method: paired moving-block bootstrap over the test evaluation windows in time order (eval stride 6, so 1 day = 48 windows).
  - Block lengths: 6 h, 12 h, 1 day and 2 days. 10,000 resamples.
  - Reports a percentile 95% CI and a two-sided re-centred p-value.
- Deep models (LSTM, GCRNN) are NOT included, because no weights were saved and they were not retrained.

## C. PEMS03 / PEMS07 and strong baselines
- Data: pems_data_availability.json. A timing probe is in pems0307_probe/.
- No STID, Graph WaveNet or AGCRN implementation exists on the machine outside site-packages.

## D. Deep input alignment (code reading only, nothing retrained)
- run_study.py line 22: T, H = 12, 12, shared by all models. deep.py takes T from cfg["T"], so the LSTM and GCRNN lookback is 12 steps.
- The deep input is get_batch(...) -> (B, N, T), flow only. LSTM uses nn.LSTM(1, d) and GCRNN uses nn.GRU(1, d).
- No calendar (time-of-day or day-of-week) features are given to either deep model.
- LSTM gets no neighbour information. GCRNN uses a k=8 Pearson-correlation adjacency (build_adj) inside graph-convolution layers on the encoded hidden state. That is spatial mixing, not the neighbour-average input feature (last 12 steps of the 8 most correlated nodes) used by ridge and LightGBM.

## Experiments still not run
1. Strong baselines STID, Graph WaveNet, AGCRN: not implemented, not run.
2. Deep input alignment (LSTM/GCRNN with 288-step lookback + calendar + neighbour features): not run.
3. PEMS03 / PEMS07 full grid: only a ridge L288_TS timing probe was run (see pems0307_probe/). No zero-handling variant was implemented.
4. Longer deep training to convergence: not run here. A separate project's follow-up (/workspace/data_efficiency/results/followup.jsonl, tag steps6k, max 6000 steps) is still running. It was only read, not modified.
5. Bootstrap comparisons that involve LSTM/GCRNN: not possible without retraining them, because no weights were saved.
6. LightGBM refits for all seeds: see lgbm_refit_check.jsonl for what finished.

## LightGBM refit status (updated)
- PEMS08 L12_TS seed 0 and PEMS08 L288_TS seeds 0, 1, 2 were refit. Their test MAEs match the official values exactly (diff 0.0), with the same tree counts and training rows.
- PEMS04 L288_TS (3 seeds), PEMS04 L12_TS seed 0 and PEMS08 L12_TS seeds 1, 2 are queued in the background. They write only into this folder.
- "seedavg_ensemble" means the average of the predictions of the 3 seeds. It is an ensemble, so its MAE (PEMS08 L288_TS: 16.110) is NOT the official per-seed mean (about 16.16). Do not report it as the official LightGBM number.

## C details: PEMS03 / PEMS07
- Both files are identical in /workspace/data_efficiency/data and /workspace/ltta_project/data (same md5). Neither was modified.
- Format: key 'data'. PEMS03 is (26208, 358, 1) = 91 days. PEMS07 is (28224, 883, 1) = 98 days. Channel 0 is flow, so cl.data.load_series reads them as they are.
- 60/20/20 split: PEMS03 train 15724 steps; PEMS07 train 16934 steps.
- Zero share of all entries: PEMS03 0.67%, PEMS07 0.45%, PEMS04 1.59%, PEMS08 0.35%.
- PEMS07 node 110 is zero for 93.2% of the series and on 84 of 98 full days. On the official test windows it is zero 94.8% of the time. This looks like a dead or missing sensor, and whether to keep or mask it needs a decision.
- Official metrics: MAE includes zero targets. Only MAPE masks y <= 1 (cl/metrics.py NPAcc).
- Supplementary check: dropping zero targets from the test MAE changes the PEMS04/PEMS08 classical MAEs by at most about 0.26, and does not change their ordering (test_mae_point_estimates.json).
- Ridge L288_TS timing probe (official code path, zeros not handled separately, not an official result): PEMS03 25 s, PEMS07 67 s. Probe test MAE: PEMS03 17.14, PEMS07 25.01.
