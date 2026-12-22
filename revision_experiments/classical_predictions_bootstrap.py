"""Refit the cheap classical models with the official code path (run_study.run_classic,
full history, official ridge grid) and keep TEST predictions per evaluation window,
then run a moving-block bootstrap over test windows.

Outputs go ONLY to this directory; results/results.jsonl is not touched.
"""
import json
import os
import sys
import time

import numpy as np

CB = "/workspace/classic_baselines"
sys.path.insert(0, CB)
os.chdir(CB)
import run_study as rs  # noqa: E402
from cl.data import get_batch, knn_neighbors, load_series, node_scaler, split_series, window_starts  # noqa: E402
from cl.features import PRESETS, FeatureBuilder  # noqa: E402
from cl.metrics import tod_table  # noqa: E402

OUT = "/workspace/classic_baselines-deliverables/revision_experiments"
CFG = dict(spd=288, eval_stride=6, val_stride=3, train_stride=1)
RIDGE_PRESETS = ["L12", "L12_T", "L12_S", "L12_TS", "L36_TS", "L144_TS", "L288_TS"]
DATASETS = ["PEMS04", "PEMS08"]
H = rs.H

official = {}
for line in open(os.path.join(CB, "results/results.jsonl")):
    r = json.loads(line)
    if r["hist_steps"] == r["full_steps"]:
        official.setdefault((r["dataset"], r["method"], r["preset"]), []).append(r)


class Capture:
    """Wraps a predictor; stores original-unit, zero-clipped predictions per window."""

    def __init__(self, fn, N, mu, sd):
        self.fn, self.N, self.mu, self.sd, self.chunks = fn, N, mu, sd, []

    def __call__(self, X):
        P = self.fn(X)
        Pw = P.reshape(-1, self.N, H)
        self.chunks.append(np.maximum(Pw * self.sd[None, :, None] + self.mu[None, :, None], 0.0).astype(np.float32))
        return P


summary = {}
for ds in DATASETS:
    series = load_series(ds, "data")
    tr, va, te = split_series(series)
    n_tr, n_va = len(tr), len(va)
    N = series.shape[1]
    test_e = n_tr + n_va + window_starts(len(te), rs.T, H, CFG["eval_stride"]) + rs.T - 1
    starts = window_starts(len(te), rs.T, H, CFG["eval_stride"])
    Y = np.concatenate([get_batch(te, starts[i:i + 256], rs.T, H)[1] for i in range(0, len(starts), 256)])
    preds = {}

    # persistence and historical average (deterministic)
    preds["persistence"] = np.concatenate([np.repeat(get_batch(te, starts[i:i + 256], rs.T, H)[0][:, :, -1:], H, axis=2)
                                     for i in range(0, len(starts), 256)])
    tab = tod_table(tr, 0, CFG["spd"])
    idx = (n_tr + n_va + starts[:, None] + rs.T + np.arange(H)[None, :]) % CFG["spd"]
    preds["hist_avg"] = tab[idx].transpose(0, 2, 1)

    for preset in RIDGE_PRESETS:
        P = PRESETS[preset]
        mu, sd = node_scaler(tr)
        nbr = knn_neighbors(tr, 8)
        fb = FeatureBuilder(series, mu, sd, nbr, CFG["spd"], H, P)
        recs = []
        orig = rs.RidgeAcc.solve

        def solve(self, lam, _o=orig):
            Wm, b = _o(self, lam)
            recs.append((lam, Wm, b))
            return Wm, b
        rs.RidgeAcc.solve = solve
        try:
            res = rs.run_classic(series, "ridge", preset, n_tr, 0, CFG)
        finally:
            rs.RidgeAcc.solve = orig
        # validation MAE per lambda, to identify the selected lambda
        val_e = n_tr + window_starts(n_va, rs.T, H, CFG["val_stride"]) + rs.T - 1
        vals = []
        for lam, Wm, b in recs:
            vr, _, _ = rs.score(lambda X, Wm=Wm, b=b: X @ Wm + b, fb, val_e, mu, sd)
            vals.append(vr["mae"])
        k = int(np.argmin(vals))  # first minimum, same as 'if v < best'
        lam, Wm, b = recs[k]
        cap = Capture(lambda X: X @ Wm + b, N, mu, sd)
        tres, _, _ = rs.score(cap, fb, test_e, mu, sd)
        preds[f"ridge[{preset}]"] = np.concatenate(cap.chunks)
        summary[(ds, f"ridge[{preset}]")] = dict(selected_lam=lam, repro_test_mae=tres["mae"],
                                                 official_test_mae=official[(ds, "ridge", preset)][0]["mae"],
                                                 run_classic_test_mae=res["mae"])

    store = {"Y": Y.astype(np.float32), "test_origin_abs": test_e}
    for name, Pp in preds.items():
        store[name] = Pp.astype(np.float32)
        mae = float(np.abs(Pp.astype(np.float64) - Y).mean())
        key = (ds, name)
        off = official.get((ds, name.split("[")[0], name.split("[")[1][:-1] if "[" in name else ""), [{}])[0]
        s = summary.setdefault(key, {})
        s.update(pred_test_mae=mae, official_test_mae=off.get("mae"),
                 match=bool(off.get("mae") is not None and abs(mae - off["mae"]) < 1e-6))
        print(ds, name, "pred mae %.6f official %.6f match %s" % (mae, off.get("mae", np.nan), s["match"]), flush=True)
    np.savez_compressed(os.path.join(OUT, f"test_predictions_classical_{ds}.npz"), **store)

with open(os.path.join(OUT, "classical_refit_check.json"), "w") as f:
    json.dump({f"{a}|{b}": v for (a, b), v in summary.items()}, f, indent=1)
