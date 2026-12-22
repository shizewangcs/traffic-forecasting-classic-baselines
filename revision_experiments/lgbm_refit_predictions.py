"""Refit LightGBM models (official code path run_study.run_classic) for the given
dataset / preset / seeds and store TEST predictions per evaluation window.
Writes ONLY to this directory."""
import argparse
import json
import os
import sys
import time

import numpy as np

CB = "/workspace/classic_baselines"
sys.path.insert(0, CB)
os.chdir(CB)
import run_study as rs  # noqa: E402
from cl.data import knn_neighbors, load_series, node_scaler, split_series, window_starts, get_batch  # noqa: E402
from cl.features import PRESETS, FeatureBuilder  # noqa: E402
import cl.gbm as gbm_mod  # noqa: E402

OUT = "/workspace/classic_baselines-deliverables/revision_experiments"
THREADS = int(os.environ.get("LGBM_THREADS", "2"))

# limit LightGBM threads so the unrelated jobs on this box are not starved
_orig_init = gbm_mod.GBMultiHorizon.fit


def fit_limited(self, X, Y, Xv, Yv):
    import lightgbm as lgb
    _LGBM = lgb.LGBMRegressor

    class L(_LGBM):
        def __init__(self, **kw):
            kw["n_jobs"] = THREADS
            super().__init__(**kw)
    lgb.LGBMRegressor = L
    try:
        return _orig_init(self, X, Y, Xv, Yv)
    finally:
        lgb.LGBMRegressor = _LGBM


gbm_mod.GBMultiHorizon.fit = fit_limited

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--preset", required=True)
ap.add_argument("--seeds", default="0,1,2")
a = ap.parse_args()
CFG = dict(spd=288, eval_stride=6, val_stride=3, train_stride=1, gbm_window_stride=3,
           max_rows=300000, gbm_estimators=400)

official = {}
for line in open(os.path.join(CB, "results/results.jsonl")):
    r = json.loads(line)
    if r["method"] == "lgbm" and r["hist_steps"] == r["full_steps"]:
        official[(r["dataset"], r["preset"], r["seed"])] = r

series = load_series(a.dataset, "data")
tr, va, te = split_series(series)
n_tr, n_va = len(tr), len(va)
N = series.shape[1]
H = rs.H
P = PRESETS[a.preset]
mu, sd = node_scaler(tr)
nbr = knn_neighbors(tr, 8)
fb = FeatureBuilder(series, mu, sd, nbr, CFG["spd"], H, P)
test_e = n_tr + n_va + window_starts(len(te), rs.T, H, CFG["eval_stride"]) + rs.T - 1

fitted = []
orig_score = rs.score


def score_capture(predict, fb_, e_all, mu_, sd_, chunk_rows=100000):
    chunks = []

    def p(X):
        out = predict(X)
        Pw = out.reshape(-1, N, H)
        chunks.append(np.maximum(Pw * sd_[None, :, None] + mu_[None, :, None], 0.0).astype(np.float32))
        return out
    r = orig_score(p, fb_, e_all, mu_, sd_, chunk_rows)
    fitted.append(np.concatenate(chunks))
    return r


rs.score = score_capture
checks = []
for seed in [int(s) for s in a.seeds.split(",")]:
    fitted.clear()
    t0 = time.perf_counter()
    res = rs.run_classic(series, "lgbm", a.preset, n_tr, seed, CFG)
    dt = time.perf_counter() - t0
    Pp = fitted[-1]
    off = official[(a.dataset, a.preset, seed)]
    np.savez_compressed(os.path.join(OUT, f"test_predictions_lgbm_{a.dataset}_{a.preset}_s{seed}.npz"),
                        pred=Pp, test_origin_abs=test_e)
    c = dict(dataset=a.dataset, preset=a.preset, seed=seed, repro_test_mae=res["mae"],
             official_test_mae=off["mae"], diff=res["mae"] - off["mae"],
             repro_n_params=res["n_params"], official_n_params=off["n_params"],
             repro_n_train_rows=res["n_train_rows"], official_n_train_rows=off["n_train_rows"],
             seconds=dt, threads=THREADS)
    checks.append(c)
    print(json.dumps(c), flush=True)

path = os.path.join(OUT, "lgbm_refit_check.jsonl")
with open(path, "a") as f:
    for c in checks:
        f.write(json.dumps(c) + "\n")
