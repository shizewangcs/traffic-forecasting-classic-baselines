"""Supplementary PEMS03/PEMS07 runs with the official classic protocol.

Writes ONLY under revision_experiments/. Does not touch results/results.jsonl.
Also reports MAE excluding zero targets, and for PEMS07 MAE excluding node 110.
"""
import json
import os
import sys
import time

import numpy as np

OUT = "/workspace/classic_baselines-deliverables/revision_experiments"
DATA_DIR = os.path.join(OUT, "data")
CB = "/workspace/classic_baselines"
sys.path.insert(0, CB)
os.chdir(CB)

from cl.data import load_series, split_series, window_starts, knn_neighbors, node_scaler
from cl.features import PRESETS, FeatureBuilder
from cl.metrics import NPAcc
import run_study as rs

RESULTS = os.path.join(OUT, "pems0307_results.jsonl")
PRED_DIR = os.path.join(OUT, "pems0307_predictions")
os.makedirs(PRED_DIR, exist_ok=True)

CFG = dict(
    spd=288, eval_stride=6, val_stride=3, train_stride=1,
    gbm_window_stride=3, max_rows=300000, gbm_estimators=400,
    T=12, H=12, deep_steps=1500, deep_d=64, deep_lr=1e-3, deep_bs=32,
    deep_eval_every=100, deep_patience=8,
)

# Main + feature + lookback presets for ridge; main presets for lgbm
RIDGE_PRESETS = ["L12", "L12_T", "L12_S", "L12_TS", "L36_TS", "L144_TS", "L288_TS"]
LGBM_PRESETS = ["L12", "L12_TS", "L288_TS"]
SEEDS = [0, 1, 2]
DATASETS = ["PEMS03", "PEMS07"]


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        for line in open(path):
            o = json.loads(line)
            keys.add((o["dataset"], o["method"], o.get("preset", ""), o["seed"], o.get("variant", "main")))
    return keys


def append(rec):
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(
        f"{rec['dataset']} {rec['method']:11s} {rec.get('preset',''):8s} s{rec['seed']} "
        f"MAE={rec['mae']:.3f} RMSE={rec['rmse']:.3f} "
        f"MAE_nz={rec.get('mae_excl_zero', float('nan')):.3f} "
        f"MAE_n110={rec.get('mae_excl_node110', float('nan')):.3f} "
        f"train={rec['train_time']:.1f}s hit_cap={rec.get('hit_step_cap')}",
        flush=True,
    )


def extra_mae_from_preds(pred, y, node110=None):
    """pred,y: (W,N,H)."""
    err = np.abs(pred.astype(np.float64) - y.astype(np.float64))
    mask_nz = y > 0
    out = {
        "mae_excl_zero": float(err[mask_nz].mean()) if mask_nz.any() else float("nan"),
        "zero_target_frac": float((~mask_nz).mean()),
    }
    if node110 is not None:
        keep = np.ones(y.shape[1], dtype=bool)
        keep[node110] = False
        out["mae_excl_node110"] = float(err[:, keep, :].mean())
        out["mae_excl_node110_and_zero"] = float(err[:, keep, :][y[:, keep, :] > 0].mean())
        # node 110 alone
        out["node110_zero_frac_test"] = float((y[:, node110, :] == 0).mean())
        out["mae_node110_only"] = float(err[:, node110, :].mean())
    return out


def collect_classical_preds(series, method, preset, hist_steps, seed, cfg):
    """Refit and return test predictions (W,N,H) and y (W,N,H) using official path logic."""
    from cl.linear import RidgeAcc
    from cl.gbm import GBMultiHorizon
    from cl.metrics import eval_persistence, eval_hist_avg, tod_table

    T, H = cfg["T"], cfg["H"]
    tr, va, te = split_series(series)
    n_tr, n_va = len(tr), len(va)
    if method == "persistence":
        starts = window_starts(len(te), T, H, cfg["eval_stride"])
        xs, ys = [], []
        for i in range(0, len(starts), 256):
            from cl.data import get_batch
            x, y = get_batch(te, starts[i:i + 256], T, H)
            xs.append(np.repeat(x[:, :, -1:], H, axis=2))
            ys.append(y)
        res = eval_persistence(te, starts, T, H)
        res.update(train_time=0.0, infer_s_per_1k=0.0, n_params=0, mae_val=None)
        return np.concatenate(xs), np.concatenate(ys), res

    if method == "hist_avg":
        starts = window_starts(len(te), T, H, cfg["eval_stride"])
        hist = tr[-hist_steps:]
        tab = tod_table(hist, n_tr - hist_steps, cfg["spd"])
        preds, ys = [], []
        from cl.data import get_batch
        for i in range(0, len(starts), 256):
            s = starts[i:i + 256]
            _, y = get_batch(te, s, T, H)
            idx = (n_tr + n_va + s[:, None] + T + np.arange(H)[None, :]) % cfg["spd"]
            pred = tab[idx].transpose(0, 2, 1)
            preds.append(pred)
            ys.append(y)
        res = eval_hist_avg(te, starts, T, H, tab, n_tr + n_va, cfg["spd"])
        res.update(train_time=0.0, infer_s_per_1k=0.0, n_params=0, mae_val=None)
        return np.concatenate(preds), np.concatenate(ys), res

    P = PRESETS[preset]
    L = P["lags"]
    hist_abs = n_tr - hist_steps
    hist = tr[-hist_steps:]
    mu, sd = node_scaler(hist)
    nbr = knn_neighbors(hist, 8)
    fb = FeatureBuilder(series, mu, sd, nbr, cfg["spd"], H, P)
    N = fb.N
    tr_e = np.arange(hist_abs + L - 1, hist_abs + hist_steps - H, cfg["train_stride"])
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
        for lam in rs.LAMBDAS:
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
        preds, ys = [], []
        accm = NPAcc(H)
        for i in range(0, len(test_e), w):
            X, _, y_raw = fb.make(test_e[i:i + w])
            Pv = (X @ Wm + b).reshape(-1, N, H)
            Pv = np.maximum(Pv * sd[None, :, None] + mu[None, :, None], 0.0)
            accm.update(Pv, y_raw)
            preds.append(Pv)
            ys.append(y_raw)
        res = accm.result()
        res.update(mae_val=best, train_time=train_time, n_params=int((fb.n_features + 1) * H),
                   infer_s_per_1k=0.0)
        return np.concatenate(preds), np.concatenate(ys), res

    # lgbm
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
    preds, ys = [], []
    accm = NPAcc(H)
    for i in range(0, len(test_e), w):
        X, _, y_raw = fb.make(test_e[i:i + w])
        Pv = gbm.predict(X).reshape(-1, N, H)
        Pv = np.maximum(Pv * sd[None, :, None] + mu[None, :, None], 0.0)
        accm.update(Pv, y_raw)
        preds.append(Pv)
        ys.append(y_raw)
    res = accm.result()
    res.update(mae_val=None, train_time=train_time,
               n_params=int(gbm.n_trees * gbm.leaves), gbm_backend=gbm.backend,
               n_train_rows=int(len(Xs)), infer_s_per_1k=0.0)
    return np.concatenate(preds), np.concatenate(ys), res


def run_deep_with_preds(series, backbone, seed, hist_steps, cfg):
    from cl.deep import run_deep, _evaluate
    # monkey: reimplement to also return predictions
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from cl.models import build_model
    from cl.utils import set_seed
    from cl.data import build_adj, get_batch, node_scaler, split_series, window_starts

    T, H = cfg["T"], cfg["H"]
    device = torch.device("cpu")
    set_seed(seed)
    tr, va, te = split_series(series)
    hist = tr[-hist_steps:]
    mu, sd = node_scaler(hist)
    model = build_model(backbone, T, H, cfg["deep_d"]).to(device)
    model.set_graph(build_adj(hist))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["deep_lr"], weight_decay=1e-5)
    mu_t = torch.from_numpy(mu).to(device)
    sd_t = torch.from_numpy(sd).to(device)
    tr_starts = window_starts(len(hist), T, H, 1)
    va_starts = window_starts(len(va), T, H, cfg["val_stride"])
    rng = np.random.RandomState(seed)
    best, best_state, bad, step = float("inf"), None, 0, 0
    t0 = time.perf_counter()
    hit_cap = True
    for step in range(1, cfg["deep_steps"] + 1):
        model.train()
        s = rng.choice(tr_starts, size=cfg["deep_bs"], replace=len(tr_starts) < cfg["deep_bs"])
        x, y = get_batch(hist, s, T, H)
        xn = (torch.from_numpy(x).to(device) - mu_t[None, :, None]) / sd_t[None, :, None]
        yn = (torch.from_numpy(y).to(device) - mu_t[None, :, None]) / sd_t[None, :, None]
        loss = F.l1_loss(model(xn), yn)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if step % cfg["deep_eval_every"] == 0 or step == cfg["deep_steps"]:
            val = _evaluate(model, va, va_starts, mu, sd, T, H, device)[0]["mae"]
            if val < best:
                best, bad = val, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["deep_patience"]:
                    hit_cap = False
                    break
    else:
        hit_cap = step >= cfg["deep_steps"]
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    te_starts = window_starts(len(te), T, H, cfg["eval_stride"])
    # collect preds
    model.eval()
    preds, ys = [], []
    with torch.no_grad():
        for i in range(0, len(te_starts), 64):
            x, y = get_batch(te, te_starts[i:i + 64], T, H)
            xt = torch.from_numpy(x).to(device)
            pred = model((xt - mu_t[None, :, None]) / sd_t[None, :, None])
            pred = (pred * sd_t[None, :, None] + mu_t[None, :, None]).cpu().numpy()
            pred = np.maximum(pred, 0.0)
            preds.append(pred)
            ys.append(y)
    P = np.concatenate(preds)
    Y = np.concatenate(ys)
    acc = NPAcc(H)
    acc.update(P, Y)
    res = acc.result()
    res.update(mae_val=best, train_time=train_time, steps_trained=step, hit_step_cap=hit_cap,
               n_params=int(sum(p.numel() for p in model.parameters())), infer_s_per_1k=0.0)
    return P, Y, res, best_state


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="PEMS03,PEMS07")
    ap.add_argument("--phase", default="classic", choices=["classic", "deep", "all"])
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--models", default="", help="optional subset, e.g. lstm or gcrnn")
    a = ap.parse_args()
    os.environ["REV_THREADS"] = str(a.threads)
    try:
        import torch
        torch.set_num_threads(a.threads)
    except ImportError:
        pass
    try:
        import lightgbm as lgb
        _orig = lgb.LGBMRegressor
        class _LGBM(_orig):
            def __init__(self, **kw):
                kw["n_jobs"] = a.threads
                super().__init__(**kw)
        lgb.LGBMRegressor = _LGBM
    except ImportError:
        pass
    datasets = a.datasets.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    done = done_keys(RESULTS)

    for ds in datasets:
        series = load_series(ds, DATA_DIR)
        n_tr = len(split_series(series)[0])
        node110 = 110 if ds == "PEMS07" else None
        print(f"== {ds} shape={series.shape} n_tr={n_tr} zero_frac={(series == 0).mean():.4f}", flush=True)

        if a.phase in ("classic", "all"):
            # persistence / hist_avg
            for method in ("persistence", "hist_avg"):
                key = (ds, method, "", 0, "main")
                if key in done:
                    continue
                pred, y, res = collect_classical_preds(series, method, "", n_tr, 0, CFG)
                extra = extra_mae_from_preds(pred, y, node110)
                rec = dict(kind="supplementary_pems0307", variant="main", dataset=ds, method=method,
                           preset="", hist_steps=int(n_tr), hist_days=n_tr / 288, seed=0, **res, **extra)
                np.savez_compressed(os.path.join(PRED_DIR, f"{ds}_{method}.npz"), pred=pred, Y=y)
                append(rec)

            for preset in RIDGE_PRESETS:
                key = (ds, "ridge", preset, 0, "main")
                if key in done:
                    continue
                pred, y, res = collect_classical_preds(series, "ridge", preset, n_tr, 0, CFG)
                extra = extra_mae_from_preds(pred, y, node110)
                rec = dict(kind="supplementary_pems0307", variant="main", dataset=ds, method="ridge",
                           preset=preset, hist_steps=int(n_tr), hist_days=n_tr / 288, seed=0, **res, **extra)
                np.savez_compressed(os.path.join(PRED_DIR, f"{ds}_ridge_{preset}.npz"), pred=pred, Y=y)
                append(rec)

            for preset in LGBM_PRESETS:
                for seed in seeds:
                    key = (ds, "lgbm", preset, seed, "main")
                    if key in done:
                        continue
                    pred, y, res = collect_classical_preds(series, "lgbm", preset, n_tr, seed, CFG)
                    extra = extra_mae_from_preds(pred, y, node110)
                    rec = dict(kind="supplementary_pems0307", variant="main", dataset=ds, method="lgbm",
                               preset=preset, hist_steps=int(n_tr), hist_days=n_tr / 288, seed=seed, **res, **extra)
                    np.savez_compressed(os.path.join(PRED_DIR, f"{ds}_lgbm_{preset}_s{seed}.npz"), pred=pred, Y=y)
                    append(rec)

        if a.phase in ("deep", "all"):
            for backbone in ("lstm", "gcrnn"):
                if a.models and backbone not in a.models.split(","):
                    continue
                for seed in seeds:
                    key = (ds, backbone, "", seed, "main")
                    if key in done:
                        continue
                    pred, y, res, state = run_deep_with_preds(series, backbone, seed, n_tr, CFG)
                    import torch
                    os.makedirs(os.path.join(OUT, "pems0307_ckpts"), exist_ok=True)
                    torch.save(state, os.path.join(OUT, "pems0307_ckpts", f"{ds}_{backbone}_s{seed}.pt"))
                    extra = extra_mae_from_preds(pred, y, node110)
                    rec = dict(kind="supplementary_pems0307", variant="main", dataset=ds, method=backbone,
                               preset="", hist_steps=int(n_tr), hist_days=n_tr / 288, seed=seed, **res, **extra)
                    np.savez_compressed(os.path.join(PRED_DIR, f"{ds}_{backbone}_s{seed}.npz"), pred=pred, Y=y)
                    append(rec)


if __name__ == "__main__":
    main()
