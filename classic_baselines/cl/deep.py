"""Optional deep baselines (LSTM, graph recurrent net) on all nodes.
Requires torch; imported only when a deep method is requested."""
import time

import numpy as np

from .data import (build_adj, get_batch, node_scaler, split_series, window_starts)
from .metrics import NPAcc


def _evaluate(model, arr, starts, mu, sd, T, H, device, batch=256):
    import torch
    model.eval()
    acc = NPAcc(H)
    n_series, t_inf = 0, 0.0
    mu_t = torch.from_numpy(mu).to(device)
    sd_t = torch.from_numpy(sd).to(device)
    with torch.no_grad():
        for i in range(0, len(starts), batch):
            x, y = get_batch(arr, starts[i:i + batch], T, H)
            xt = torch.from_numpy(x).to(device)
            t0 = time.perf_counter()
            pred = model((xt - mu_t[None, :, None]) / sd_t[None, :, None])
            pred = (pred * sd_t[None, :, None] + mu_t[None, :, None]).cpu().numpy()
            t_inf += time.perf_counter() - t0
            acc.update(np.maximum(pred, 0.0), y)
            n_series += x.shape[0] * x.shape[1]
    return acc.result(), t_inf, n_series


def run_deep(series, backbone, seed, hist_steps, cfg):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from .models import build_model
    from .utils import set_seed

    T, H = cfg["T"], cfg["H"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
                    break
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    res, t_inf, n_ser = _evaluate(model, te, window_starts(len(te), T, H, cfg["eval_stride"]),
                                  mu, sd, T, H, device)
    res.update(mae_val=best, train_time=train_time, infer_s_per_1k=t_inf / max(n_ser, 1) * 1000,
               n_params=int(sum(p.numel() for p in model.parameters())), steps_trained=step)
    return res
