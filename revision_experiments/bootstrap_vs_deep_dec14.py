"""Paired moving-block bootstrap: simple models vs deep / strong baselines (Dec 14).

Same method as block_bootstrap.py: per-window MAE (mean over nodes and 12 horizons),
paired moving-block bootstrap over test evaluation windows in time order (eval stride 6,
1 day = 48 windows), 10,000 resamples, percentile 95% CI, two-sided re-centred p-value.
Only 1-day blocks are reported here (as requested). Writes only *_dec14 files.
Difference = MAE(simple model A) - MAE(deep/strong model B); negative => simple model better.
"""
import glob
import json
import os

import numpy as np

OUT = "/workspace/classic_baselines-deliverables/revision_experiments"
B = 10000
L = 48
RNG_SEED = 20261210


def per_window_mae(P, Y):
    return np.abs(P.astype(np.float64) - Y.astype(np.float64)).mean(axis=(1, 2))


def mbb_indices(W, L, B, rng):
    n_blocks = int(np.ceil(W / L))
    starts = rng.integers(0, W - L + 1, size=(B, n_blocks))
    return (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :W]


results, notes = [], []
for ds in ["PEMS04", "PEMS08"]:
    z = np.load(os.path.join(OUT, f"test_predictions_classical_{ds}.npz"))
    Y = z["Y"]
    simple = {k: z[k] for k in z.files if k not in ("Y", "test_origin_abs")}
    lg = {}
    for f in sorted(glob.glob(os.path.join(OUT, f"test_predictions_lgbm_{ds}_*_s*.npz"))):
        base = os.path.basename(f)[len(f"test_predictions_lgbm_{ds}_"):-4]
        preset, seed = base.rsplit("_s", 1)
        q = np.load(f)
        assert np.array_equal(q["test_origin_abs"], z["test_origin_abs"])
        lg.setdefault(preset, {})[int(seed)] = q["pred"]
    for preset, sd in lg.items():
        for s, P in sd.items():
            simple[f"lgbm[{preset}]_s{s}"] = P
        if len(sd) == 3:
            simple[f"lgbm[{preset}]_seedavg_ensemble"] = np.mean([sd[s] for s in sorted(sd)], axis=0)

    others = {}
    for f in sorted(glob.glob(os.path.join(OUT, "strong_baselines_predictions", f"{ds}_*_s*.npz"))):
        tag = os.path.basename(f)[:-4]
        q = np.load(f)
        if q["Y"].shape != Y.shape or not np.array_equal(q["Y"], Y):
            notes.append(f"{tag}: target array differs from official test windows; skipped")
            continue
        others[tag[len(ds) + 1:]] = q["pred"]
    for f in sorted(glob.glob(os.path.join(OUT, "deep_align_predictions", f"{ds}_*_s*.npz"))):
        tag = os.path.basename(f)[:-4]
        q = np.load(f)
        if q["Y"].shape != Y.shape or not np.array_equal(q["Y"], Y):
            notes.append(f"{tag}: target array differs from official test windows; skipped")
            continue
        others["align_" + tag[len(ds) + 1:]] = q["pred"]
    if not others:
        notes.append(f"{ds}: no deep/strong predictions available")
        continue
    W = len(Y)
    rng = np.random.default_rng(RNG_SEED)
    idx = mbb_indices(W, L, B, rng)
    la = {m: per_window_mae(P, Y) for m, P in simple.items()}
    lb = {m: per_window_mae(P, Y) for m, P in others.items()}
    for b, lbv in lb.items():
        for a, lav in la.items():
            d = lav - lbv
            obs = float(d.mean())
            bd = d[idx].mean(axis=1)
            c = bd - obs
            p = float(min(1.0, 2 * min(np.mean(c >= abs(obs)), np.mean(c <= -abs(obs)))))
            lo, hi = np.percentile(bd, [2.5, 97.5])
            results.append(dict(dataset=ds, simple_model_a=a, deep_or_strong_b=b,
                                mae_a=float(lav.mean()), mae_b=float(lbv.mean()),
                                diff_mae_a_minus_b=obs, ci95_low=float(lo), ci95_high=float(hi),
                                p_two_sided=p, block="1day", block_eval_windows=L, n_test_windows=W,
                                n_boot=B, ci_excludes_zero=bool(lo > 0 or hi < 0)))

json.dump(dict(results=results, notes=notes), open(os.path.join(OUT, "bootstrap_vs_deep_dec14.json"), "w"), indent=1)
lines = ["# Paired moving-block bootstrap: simple models vs deep / strong baselines (Dec 14)", "",
         "diff = MAE(simple A) - MAE(deep/strong B); negative means the simple model has lower MAE.",
         "1-day blocks (48 evaluation windows), 10,000 resamples, percentile 95% CI, two-sided re-centred p.", ""]
if notes:
    lines += ["Notes:"] + [f"- {n}" for n in notes] + [""]
lines += ["| dataset | simple A | deep/strong B | MAE A | MAE B | diff A-B | 95% CI | p |", "|---|---|---|---|---|---|---|---|"]
for r in results:
    p = "<0.0002" if r["p_two_sided"] < 0.0002 else f"{r['p_two_sided']:.4f}"
    lines.append(f"| {r['dataset']} | {r['simple_model_a']} | {r['deep_or_strong_b']} | {r['mae_a']:.3f} | {r['mae_b']:.3f} | "
                 f"{r['diff_mae_a_minus_b']:+.3f} | [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}] | {p} |")
open(os.path.join(OUT, "bootstrap_vs_deep_dec14.md"), "w").write("\n".join(lines) + "\n")
print(len(results), "comparisons;", notes)
for r in results:
    if r["simple_model_a"] in ("ridge[L288_TS]", "ridge[L12_TS]", "lgbm[L288_TS]_seedavg_ensemble"):
        print(r["dataset"], r["simple_model_a"], "vs", r["deep_or_strong_b"], f"{r['diff_mae_a_minus_b']:+.3f} [{r['ci95_low']:+.3f},{r['ci95_high']:+.3f}] p={r['p_two_sided']:.4f}")
