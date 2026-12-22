"""Linear / gradient-boosting vs deep models on traffic forecasting (resumable).

    python run_study.py --smoke                       # pipeline check, no real data
    python run_study.py --datasets PEMS04,PEMS08      # CPU-only study (no deep models)
    python run_study.py --with_deep                   # also LSTM and graph recurrent net (needs torch)

Experiments: main (full history), history (data efficiency), features
(feature-group ablation), lookback (lag-length ablation).
"""
import argparse
import time

import numpy as np

from cl.data import (knn_neighbors, load_series, node_scaler, split_series, window_starts)
from cl.features import PRESETS, FeatureBuilder
from cl.gbm import GBMultiHorizon
from cl.linear import RidgeAcc
from cl.metrics import NPAcc, eval_hist_avg, eval_persistence, tod_table
from cl.utils import append_jsonl, read_jsonl

T, H = 12, 12  # window definition shared by ALL models
DET_METHODS = ("persistence", "hist_avg", "ridge")  # deterministic -> one seed
LAMBDAS = [1e-8, 1e-6, 1e-4, 1e-2, 1e-1]


def score(predict, fb, e_all, mu, sd, chunk_rows=100000):
    """Predict normalised targets with `predict`, convert to original units,
    clip at zero, accumulate metrics. Returns (metrics, seconds, n_series)."""
    N = fb.N
    w = max(1, chunk_rows // N)
    acc = NPAcc(H)
    t_all, n_ser = 0.0, 0
    for i in range(0, len(e_all), w):
        t0 = time.perf_counter()
        X, _, y_raw = fb.make(e_all[i:i + w])
        P = predict(X).reshape(-1, N, H)
        t_all += time.perf_counter() - t0
        acc.update(np.maximum(P * sd[None, :, None] + mu[None, :, None], 0.0), y_raw)
        n_ser += P.shape[0] * N
    return acc.result(), t_all, n_ser


def run_classic(series, method, preset_name, hist_steps, seed, cfg):
    P = PRESETS[preset_name]
    L, spd = P["lags"], cfg["spd"]
    tr, va, te = split_series(series)
    n_tr, n_va = len(tr), len(va)
    hist_abs = n_tr - hist_steps
    hist = tr[-hist_steps:]
    mu, sd = node_scaler(hist)
    nbr = knn_neighbors(hist, 8)
    fb = FeatureBuilder(series, mu, sd, nbr, spd, H, P)
    N = fb.N
    tr_e = np.arange(hist_abs + L - 1, hist_abs + hist_steps - H, cfg["train_stride"])
    if len(tr_e) < 30:
        return None  # history too short for this lookback
    val_e = n_tr + window_starts(n_va, T, H, cfg["val_stride"]) + T - 1
    test_e = n_tr + n_va + window_starts(len(te), T, H, cfg["eval_stride"]) + T - 1
    w = max(1, 100000 // N)
    rng = np.random.RandomState(seed)
    t0 = time.perf_counter()

    if method == "ridge":
        acc = RidgeAcc(fb.n_features, H)
        for i in range(0, len(tr_e), w):
            X, Y, _ = fb.make(tr_e[i:i + w])
            acc.add(X, Y)
        cache = []
        for i in range(0, len(val_e), w):
            X, _, y_raw = fb.make(val_e[i:i + w])
            cache.append((X, y_raw))
        best, best_wb = float("inf"), None
        for lam in LAMBDAS:
            Wm, b = acc.solve(lam)
            va_acc = NPAcc(H)
            for X, y_raw in cache:
                Pv = (X @ Wm + b).reshape(-1, N, H)
                va_acc.update(np.maximum(Pv * sd[None, :, None] + mu[None, :, None], 0.0), y_raw)
            v = va_acc.result()["mae"]
            if v < best:
                best, best_wb = v, (Wm, b)
        Wm, b = best_wb
        train_time = time.perf_counter() - t0
        res, t_inf, n_ser = score(lambda X: X @ Wm + b, fb, test_e, mu, sd)
        res.update(mae_val=best, n_params=int((fb.n_features + 1) * H))
    else:  # lgbm
        gw = tr_e[::cfg["gbm_window_stride"]]
        p_keep = min(1.0, cfg["max_rows"] / max(len(gw) * N, 1))
        Xs, Ys = [], []
        for i in range(0, len(gw), w):
            X, Y, _ = fb.make(gw[i:i + w])
            keep = rng.rand(len(X)) < p_keep
            Xs.append(X[keep])
            Ys.append(Y[keep])
        Xs, Ys = np.concatenate(Xs), np.concatenate(Ys)
        vs = val_e[::2]
        Xv, Yv = [], []
        for i in range(0, len(vs), w):
            X, Y, _ = fb.make(vs[i:i + w])
            keep = rng.rand(len(X)) < min(1.0, 50000 / max(len(vs) * N, 1))
            Xv.append(X[keep])
            Yv.append(Y[keep])
        Xv, Yv = np.concatenate(Xv), np.concatenate(Yv)
        gbm = GBMultiHorizon(H, seed, cfg["gbm_estimators"]).fit(Xs, Ys, Xv, Yv)
        train_time = time.perf_counter() - t0
        res, t_inf, n_ser = score(gbm.predict, fb, test_e, mu, sd)
        res.update(mae_val=None, n_params=int(gbm.n_trees * gbm.leaves),
                   gbm_backend=gbm.backend, n_train_rows=int(len(Xs)))
    res.update(train_time=train_time, infer_s_per_1k=t_inf / max(n_ser, 1) * 1000)
    return res


def run_baseline(series, method, hist_steps, cfg):
    tr, va, te = split_series(series)
    n_tr, n_va = len(tr), len(va)
    starts = window_starts(len(te), T, H, cfg["eval_stride"])
    if method == "persistence":
        res = eval_persistence(te, starts, T, H)
    else:
        hist = tr[-hist_steps:]
        res = eval_hist_avg(te, starts, T, H, tod_table(hist, n_tr - hist_steps, cfg["spd"]),
                            n_tr + n_va, cfg["spd"])
    res.update(mae_val=None, train_time=0.0, infer_s_per_1k=0.0, n_params=0)
    return res


def build_tasks(exps, hist_steps_list, full, deep_models):
    tasks = set()
    for e in exps:
        if e == "main":
            tasks |= {("persistence", "", full), ("hist_avg", "", full)}
            tasks |= {(m, p, full) for m in ("ridge", "lgbm") for p in ("L12", "L12_TS", "L288_TS")}
            tasks |= {(m, "", full) for m in deep_models}
        elif e == "history":
            tasks |= {("hist_avg", "", h) for h in hist_steps_list}
            tasks |= {(m, "L12_TS", h) for m in ("ridge", "lgbm") for h in hist_steps_list}
            tasks |= {(m, "", h) for m in deep_models for h in hist_steps_list}
        elif e == "features":
            tasks |= {(m, p, full) for m in ("ridge", "lgbm")
                      for p in ("L12", "L12_T", "L12_S", "L12_TS")}
        elif e == "lookback":
            tasks |= {(m, p, full) for m in ("ridge", "lgbm")
                      for p in ("L12_TS", "L36_TS", "L144_TS", "L288_TS")}
    return sorted(tasks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="PEMS04,PEMS08")
    ap.add_argument("--seeds", default="0,1,2", help="used by lgbm and deep models only")
    ap.add_argument("--experiments", default="main,history,features,lookback")
    ap.add_argument("--history_days", default="1,3,7,14,21,28,full")
    ap.add_argument("--with_deep", action="store_true")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="results/results.jsonl")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--spd", type=int, default=288, help="samples per day")
    ap.add_argument("--eval_stride", type=int, default=6)
    ap.add_argument("--val_stride", type=int, default=3)
    ap.add_argument("--train_stride", type=int, default=1)
    ap.add_argument("--gbm_window_stride", type=int, default=3)
    ap.add_argument("--max_rows", type=int, default=300000, help="rows used to train each lgbm")
    ap.add_argument("--gbm_estimators", type=int, default=400)
    ap.add_argument("--deep_steps", type=int, default=1500)
    ap.add_argument("--deep_d", type=int, default=64)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    cfg = dict(spd=a.spd, eval_stride=a.eval_stride, val_stride=a.val_stride,
               train_stride=a.train_stride, gbm_window_stride=a.gbm_window_stride,
               max_rows=a.max_rows, gbm_estimators=a.gbm_estimators, T=T, H=H,
               deep_steps=a.deep_steps, deep_d=a.deep_d, deep_lr=1e-3, deep_bs=32,
               deep_eval_every=100, deep_patience=8)
    datasets, seeds = a.datasets.split(","), [int(s) for s in a.seeds.split(",")]
    exps, hist_tokens = a.experiments.split(","), a.history_days.split(",")
    out, tag = a.out, a.tag
    if a.smoke:
        datasets, seeds, hist_tokens = ["SYN_A"], [0, 1], ["1", "4", "full"]
        cfg.update(max_rows=20000, gbm_estimators=30, deep_steps=60, deep_d=16,
                   deep_eval_every=20, deep_patience=3)
        out, tag = "results/smoke.jsonl", "smoke"
    deep_models = ["lstm", "gcrnn"] if a.with_deep else []

    done = {(r["tag"], r["dataset"], r["method"], r["preset"], r["hist_steps"], r["seed"])
            for r in read_jsonl(out)}
    for ds in datasets:
        series = load_series(ds, a.data_dir)
        n_tr = len(split_series(series)[0])
        hs_list = sorted({n_tr if h == "full" else min(int(round(float(h) * a.spd)), n_tr)
                          for h in hist_tokens})
        for (method, preset, hs) in build_tasks(exps, hs_list, n_tr, deep_models):
            for seed in (seeds if method not in DET_METHODS else [0]):
                if (tag, ds, method, preset, hs, seed) in done:
                    continue
                if method in ("persistence", "hist_avg"):
                    res = run_baseline(series, method, hs, cfg)
                elif method in ("ridge", "lgbm"):
                    res = run_classic(series, method, preset, hs, seed, cfg)
                else:
                    from cl.deep import run_deep
                    res = run_deep(series, method, seed, hs, cfg)
                if res is None:
                    print(f"skip {ds} {method}[{preset}] hist={hs / a.spd:.1f}d (history shorter than lookback)")
                    continue
                P = PRESETS.get(preset, {})
                rec = dict(kind="classic", tag=tag, dataset=ds, method=method, preset=preset,
                           lags=P.get("lags"), time=P.get("time"), spatial=P.get("spatial"),
                           hist_steps=int(hs), hist_days=hs / a.spd, full_steps=int(n_tr),
                           seed=seed, eval_stride=a.eval_stride, **res)
                append_jsonl(out, rec)
                print(f"{ds} {method:11s} {preset:8s} s{seed} hist={rec['hist_days']:5.1f}d | "
                      f"MAE={rec['mae']:.3f} RMSE={rec['rmse']:.3f} train={rec['train_time']:.1f}s",
                      flush=True)
