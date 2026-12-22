## SYN_A: main comparison, full training history (test split)

Deterministic models (persistence, hist_avg, ridge) have one run (std 0). `params` for lgbm = total leaves; for ridge = coefficients.

| model | MAE | RMSE | MAPE % | train s | infer s/1k series | params | n seeds |
|---|---|---|---|---|---|---|---|
| persistence | 13.86 ± 0.00 | 18.85 ± 0.00 | 8.87 ± 0.00 | 0.0 | 0.000 | 0 | 1 |
| hist_avg | 36.20 ± 0.00 | 43.90 ± 0.00 | 20.14 ± 0.00 | 0.0 | 0.000 | 0 | 1 |
| ridge[L12] | 11.79 ± 0.00 | 16.54 ± 0.00 | 7.21 ± 0.00 | 0.1 | 0.000 | 156 | 1 |
| ridge[L12_TS] | 7.70 ± 0.00 | 10.71 ± 0.00 | 4.58 ± 0.00 | 0.1 | 0.001 | 432 | 1 |
| ridge[L288_TS] | 7.03 ± 0.00 | 9.94 ± 0.00 | 3.95 ± 0.00 | 1.1 | 0.003 | 3744 | 1 |
| lgbm[L12] | 10.03 ± 0.03 | 14.55 ± 0.04 | 5.75 ± 0.02 | 71.7 | 0.019 | 11160 | 2 |
| lgbm[L12_TS] | 8.60 ± 0.01 | 12.15 ± 0.01 | 4.95 ± 0.00 | 63.4 | 0.014 | 11160 | 2 |
| lgbm[L288_TS] | 8.50 ± 0.01 | 12.12 ± 0.00 | 4.76 ± 0.01 | 192.6 | 0.021 | 11160 | 2 |

## SYN_A: test MAE by training history (days)

| model | 1.0 | 4.0 | 8.33 |
|---|---|---|---|
| hist_avg | 60.66 ± 0.00 | 21.83 ± 0.00 | 36.20 ± 0.00 |
| ridge[L12_TS] | 8.41 ± 0.00 | 7.68 ± 0.00 | 7.70 ± 0.00 |
| lgbm[L12_TS] | 9.63 ± 0.20 | 8.64 ± 0.02 | 8.60 ± 0.01 |

## SYN_A: data-efficiency summary (eps = 0.05)

| model | days to within 5% of own full-data MAE (median [min,max]) |
|---|---|
| ridge[L12_TS] | 4 [4, 4] |
| lgbm[L12_TS] | 4 [4, 4] |

## SYN_A: ablation, feature groups (lookback 12) (test MAE)

| preset | ridge | lgbm |
|---|---|---|
| L12 | 11.79 ± 0.00 | 10.03 ± 0.03 |
| L12_T | 9.09 ± 0.00 | 8.84 ± 0.06 |
| L12_S | 8.20 ± 0.00 | 8.81 ± 0.04 |
| L12_TS | 7.70 ± 0.00 | 8.60 ± 0.01 |

## SYN_A: ablation, lookback length (with calendar + neighbour features) (test MAE)

| preset | ridge | lgbm |
|---|---|---|
| L12_TS | 7.70 ± 0.00 | 8.60 ± 0.01 |
| L36_TS | 7.59 ± 0.00 | 8.53 ± 0.01 |
| L144_TS | 7.36 ± 0.00 | 8.53 ± 0.01 |
| L288_TS | 7.03 ± 0.00 | 8.50 ± 0.01 |

## SYN_A: MAE at forecast steps

| model | MAE h3 | MAE h6 | MAE h12 |
|---|---|---|---|
| persistence | 8.79 | 13.36 | 21.89 |
| hist_avg | 36.34 | 36.14 | 35.79 |
| ridge[L12] | 8.24 | 11.62 | 17.28 |
| ridge[L12_TS] | 6.63 | 8.06 | 9.37 |
| ridge[L288_TS] | 6.40 | 7.48 | 8.01 |
| lgbm[L12] | 7.68 | 10.24 | 13.52 |
| lgbm[L12_TS] | 7.11 | 8.98 | 10.78 |
| lgbm[L288_TS] | 7.14 | 8.92 | 10.40 |
