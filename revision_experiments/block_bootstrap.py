"""Moving-block bootstrap over test evaluation windows (paired across models).

Per-window loss = mean |pred - y| over nodes and the 12 horizon steps (the official
MAE is the mean of these per-window losses, since every window has N*12 values).
Blocks are contiguous runs of evaluation windows along time; eval stride = 6 steps,
so one day (288 steps) = 48 evaluation windows. Blocks are drawn with replacement
(moving-block bootstrap, start positions uniform in [0, W-L]), concatenated and
truncated to W windows. The same resampled indices are used for every model (paired).

Two-sided bootstrap p-value: 2 * min(share(diff* <= 0), share(diff* >= 0)), capped at 1,
with diff* re-centred at the observed diff (null imposed). 95% CI = percentile interval
of the bootstrap diffs.
"""
import glob
import json
import os

import numpy as np

OUT = "/workspace/classic_baselines-deliverables/revision_experiments"
B = 10000
BLOCK_WINDOWS = {"6h": 12, "12h": 24, "1day": 48, "2day": 96}
RNG_SEED = 20261210


def per_window_mae(P, Y):
    return np.abs(P.astype(np.float64) - Y.astype(np.float64)).mean(axis=(1, 2))


def mbb_indices(W, L, B, rng):
    n_blocks = int(np.ceil(W / L))
    starts = rng.integers(0, W - L + 1, size=(B, n_blocks))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :W]
    return idx


results = []
point = []
for ds in ["PEMS04", "PEMS08"]:
    z = np.load(os.path.join(OUT, f"test_predictions_classical_{ds}.npz"))
    Y = z["Y"]
    models = {}
    for k in z.files:
        if k not in ("Y", "test_origin_abs"):
            models[k] = z[k]
    lgbm_seeds = {}
    for f in sorted(glob.glob(os.path.join(OUT, f"test_predictions_lgbm_{ds}_*_s*.npz"))):
        base = os.path.basename(f)[len(f"test_predictions_lgbm_{ds}_"):-4]
        preset, seed = base.rsplit("_s", 1)
        lz = np.load(f)
        assert np.array_equal(lz["test_origin_abs"], z["test_origin_abs"])
        lgbm_seeds.setdefault(preset, {})[int(seed)] = lz["pred"]
    for preset, sd in lgbm_seeds.items():
        for s, Pp in sd.items():
            models[f"lgbm[{preset}]_s{s}"] = Pp
        if len(sd) == 3:
            models[f"lgbm[{preset}]_seedavg_ensemble"] = np.mean([sd[s] for s in sorted(sd)], axis=0)

    losses = {m: per_window_mae(P, Y) for m, P in models.items()}
    W = len(Y)
    names = list(models)
    # point estimates per model, incl. target-zero-masked MAE (supplementary sensitivity)
    mask = Y > 0
    for m, P in models.items():
        point.append(dict(dataset=ds, model=m, test_mae=float(losses[m].mean()),
                          test_mae_excluding_zero_targets=float(np.abs(P.astype(np.float64) - Y.astype(np.float64))[mask].mean()),
                          zero_target_frac=float((~mask).mean())))
    comps = []
    # ridge feature/lookback comparisons
    for a, b in [("ridge[L288_TS]", "ridge[L12_TS]"), ("ridge[L12_TS]", "ridge[L12]"),
                 ("ridge[L12_T]", "ridge[L12]"), ("ridge[L12_S]", "ridge[L12]"),
                 ("ridge[L12_TS]", "ridge[L12_T]"), ("ridge[L12_TS]", "ridge[L12_S]"),
                 ("ridge[L288_TS]", "ridge[L144_TS]"), ("ridge[L12_T]", "ridge[L12_S]"), ("ridge[L288_TS]", "persistence"),
                 ("ridge[L288_TS]", "hist_avg")]:
        comps.append((a, b))
    for m in names:
        if m.startswith("lgbm["):
            for b in ["ridge[L288_TS]", "ridge[L12_TS]"]:
                comps.append((m, b))
    lgb_names = [m for m in names if m.startswith("lgbm[")]
    for i in range(len(lgb_names)):
        for j in range(i + 1, len(lgb_names)):
            pa, pb = lgb_names[i].split("]")[0], lgb_names[j].split("]")[0]
            if pa != pb:
                comps.append((lgb_names[i], lgb_names[j]))

    for bl_name, L in BLOCK_WINDOWS.items():
        rng = np.random.default_rng(RNG_SEED)
        idx = mbb_indices(W, L, B, rng)
        for a, b in comps:
            d = losses[a] - losses[b]
            obs = float(d.mean())
            bd = d[idx].mean(axis=1)
            centred = bd - obs
            p = float(min(1.0, 2 * min(np.mean(centred >= abs(obs)), np.mean(centred <= -abs(obs)))))
            lo, hi = np.percentile(bd, [2.5, 97.5])
            results.append(dict(dataset=ds, model_a=a, model_b=b, diff_mae_a_minus_b=obs,
                                mae_a=float(losses[a].mean()), mae_b=float(losses[b].mean()),
                                block=bl_name, block_eval_windows=L, block_steps=L * 6,
                                n_test_windows=W, n_boot=B, ci95_low=float(lo), ci95_high=float(hi),
                                boot_se=float(bd.std(ddof=1)), p_two_sided=p,
                                ci_excludes_zero=bool(lo > 0 or hi < 0)))

with open(os.path.join(OUT, "block_bootstrap_results.json"), "w") as f:
    json.dump(results, f, indent=1)

with open(os.path.join(OUT, "test_mae_point_estimates.json"), "w") as f:
    json.dump(point, f, indent=1)
import csv
with open(os.path.join(OUT, "block_bootstrap_results.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    w.writeheader()
    w.writerows(results)
for r in results:
    print("%s %-26s - %-18s %-5s diff=%+.3f CI=[%+.3f,%+.3f] p=%.4f" % (
        r["dataset"], r["model_a"], r["model_b"], r["block"], r["diff_mae_a_minus_b"],
        r["ci95_low"], r["ci95_high"], r["p_two_sided"]))
