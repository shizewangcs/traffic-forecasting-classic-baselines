"""Wall-clock probe only. Prints train/infer time and sizes, not test metrics."""
import time
import sys
import numpy as np

from cl.data import load_series, split_series
from run_study import run_classic


def default_cfg(**kw):
    cfg = dict(spd=288, eval_stride=6, val_stride=3, train_stride=1,
               gbm_window_stride=3, max_rows=300000, gbm_estimators=400,
               T=12, H=12, deep_steps=1500, deep_d=64, deep_lr=1e-3,
               deep_bs=32, deep_eval_every=100, deep_patience=8)
    cfg.update(kw)
    return cfg


def probe_classic(ds, method, preset, estimators=None, max_rows=None):
    series = load_series(ds, "data")
    n_tr = len(split_series(series)[0])
    cfg = default_cfg()
    if estimators is not None:
        cfg["gbm_estimators"] = estimators
    if max_rows is not None:
        cfg["max_rows"] = max_rows
    t0 = time.perf_counter()
    res = run_classic(series, method, preset, n_tr, seed=0, cfg=cfg)
    wall = time.perf_counter() - t0
    keys = ["train_time", "infer_s_per_1k", "n_params"]
    extra = {k: res.get(k) for k in keys}
    if "n_train_rows" in res:
        extra["n_train_rows"] = res["n_train_rows"]
    if "gbm_backend" in res:
        extra["gbm_backend"] = res["gbm_backend"]
    print(f"PROBE classic {ds} {method}[{preset}] estimators={cfg['gbm_estimators']} "
          f"max_rows={cfg['max_rows']} wall={wall:.1f}s {extra}", flush=True)
    return wall


def probe_deep_budget(ds, backbone, n_steps=50, d=64):
    """Time a few training steps + one val eval; do not report accuracy."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from cl.data import build_adj, get_batch, node_scaler, split_series, window_starts
    from cl.models import build_model
    from cl.utils import set_seed

    T, H = 12, 12
    series = load_series(ds, "data")
    set_seed(0)
    tr, va, te = split_series(series)
    mu, sd = node_scaler(tr)
    device = torch.device("cpu")
    model = build_model(backbone, T, H, d).to(device)
    model.set_graph(build_adj(tr))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    mu_t = torch.from_numpy(mu).to(device)
    sd_t = torch.from_numpy(sd).to(device)
    tr_starts = window_starts(len(tr), T, H, 1)
    va_starts = window_starts(len(va), T, H, 3)
    rng = np.random.RandomState(0)
    # warmup
    s = rng.choice(tr_starts, size=32, replace=False)
    x, y = get_batch(tr, s, T, H)
    xn = (torch.from_numpy(x).to(device) - mu_t[None, :, None]) / sd_t[None, :, None]
    yn = (torch.from_numpy(y).to(device) - mu_t[None, :, None]) / sd_t[None, :, None]
    loss = F.l1_loss(model(xn), yn)
    loss.backward()
    opt.zero_grad()

    t0 = time.perf_counter()
    for step in range(n_steps):
        model.train()
        s = rng.choice(tr_starts, size=32, replace=len(tr_starts) < 32)
        x, y = get_batch(tr, s, T, H)
        xn = (torch.from_numpy(x).to(device) - mu_t[None, :, None]) / sd_t[None, :, None]
        yn = (torch.from_numpy(y).to(device) - mu_t[None, :, None]) / sd_t[None, :, None]
        loss = F.l1_loss(model(xn), yn)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
    train_s = time.perf_counter() - t0

    # one val eval (no metrics printed)
    from cl.deep import _evaluate
    t1 = time.perf_counter()
    _evaluate(model, va, va_starts, mu, sd, T, H, device)
    eval_s = time.perf_counter() - t1
    n_params = int(sum(p.numel() for p in model.parameters()))
    per_step = train_s / n_steps
    est_1500 = per_step * 1500 + eval_s * (1500 / 100)
    est_800 = per_step * 800 + eval_s * (800 / 100)
    est_400 = per_step * 400 + eval_s * (400 / 100)
    print(f"PROBE deep {ds} {backbone} d={d} steps={n_steps} "
          f"train_s={train_s:.1f} per_step={per_step:.3f}s val_eval={eval_s:.1f}s "
          f"n_params={n_params} est_if_no_earlystop: 1500={est_1500/60:.1f}min "
          f"800={est_800/60:.1f}min 400={est_400/60:.1f}min", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "ridge"):
        probe_classic("PEMS08", "ridge", "L288_TS")
        probe_classic("PEMS08", "ridge", "L12_TS")
    if what in ("all", "gbm12"):
        probe_classic("PEMS08", "lgbm", "L12_TS")
    if what in ("all", "gbm288"):
        probe_classic("PEMS08", "lgbm", "L288_TS")
    if what in ("all", "deep"):
        probe_deep_budget("PEMS08", "lstm", n_steps=40, d=64)
        probe_deep_budget("PEMS08", "gcrnn", n_steps=40, d=64)
        probe_deep_budget("PEMS04", "lstm", n_steps=30, d=64)
