"""Deep input alignment: LSTM / GCRNN with longer lookback and calendar features.

Separate from the official cl/deep.py path. Outputs only under revision_experiments/.
Variants:
  - T12_flow: official-like (T=12, flow only) — control, optional
  - T288_flow: lookback 288, flow only
  - T288_cal: lookback 288 + time-of-day / day-of-week channels
  - T288_cal_nbr: lookback 288 + calendar + neighbour-average channel (k=8)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = "/workspace/classic_baselines-deliverables/revision_experiments"
CB = "/workspace/classic_baselines"
sys.path.insert(0, CB)

from cl.data import (build_adj, knn_neighbors, load_series, node_scaler, split_series,
                     window_starts)
from cl.metrics import NPAcc
from cl.utils import set_seed

RESULTS = os.path.join(OUT, "deep_align_results.jsonl")
CKPT_DIR = os.path.join(OUT, "deep_align_ckpts")
PRED_DIR = os.path.join(OUT, "deep_align_predictions")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)


def done_keys():
    keys = set()
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            o = json.loads(line)
            keys.add((o["dataset"], o["method"], o["variant"], o["seed"]))
    return keys


def append(rec):
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(
        f"{rec['dataset']} {rec['method']} {rec['variant']} s{rec['seed']} "
        f"MAE={rec['mae']:.3f} val={rec['mae_val']:.3f} steps={rec['steps_trained']} "
        f"hit_cap={rec['hit_step_cap']} train={rec['train_time']:.1f}s",
        flush=True,
    )


class AlignedLSTM(nn.Module):
    def __init__(self, in_ch, d, H, layers=2):
        super().__init__()
        self.rnn = nn.LSTM(in_ch, d, num_layers=layers, batch_first=True)
        self.head = nn.Linear(d, H)

    def set_graph(self, adj):
        pass

    def forward(self, x):  # x: (B,N,T,C)
        B, N, T, C = x.shape
        out, _ = self.rnn(x.reshape(B * N, T, C))
        return self.head(out[:, -1]).reshape(B, N, -1)


class AlignedGCRNN(nn.Module):
    def __init__(self, in_ch, d, H, layers=2):
        super().__init__()
        self.gru = nn.GRU(in_ch, d, batch_first=True)
        self.gc = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.head = nn.Linear(d, H)
        self.adj = None

    def set_graph(self, adj):
        self.adj = torch.as_tensor(adj, dtype=torch.float32)

    def forward(self, x):
        if self.adj is None:
            raise RuntimeError("call set_graph first")
        B, N, T, C = x.shape
        out, _ = self.gru(x.reshape(B * N, T, C))
        h = out[:, -1].reshape(B, N, -1)
        if self.adj.device != h.device:
            self.adj = self.adj.to(h.device)
        for lin in self.gc:
            h = h + torch.relu(torch.matmul(self.adj, lin(h)))
        return self.head(h)


def make_batch(series, starts, T, H, mu, sd, spd, nbr_series=None, use_cal=False):
    """Return x (B,N,T,C) normalised, y (B,N,H) raw, yn (B,N,H) normalised."""
    starts = np.asarray(starts)
    ix = starts[:, None] + np.arange(T)[None, :]
    iy = starts[:, None] + T + np.arange(H)[None, :]
    # flow
    x_flow = series[ix].transpose(0, 2, 1)  # B,N,T
    y = series[iy].transpose(0, 2, 1)
    xn = (x_flow - mu[None, :, None]) / sd[None, :, None]
    parts = [xn[..., None]]
    if nbr_series is not None:
        xn_nbr = nbr_series[ix].transpose(0, 2, 1)
        parts.append(xn_nbr[..., None])
    if use_cal:
        # time features at each of the T steps (same for all nodes)
        abs_t = ix  # B,T
        tod = (abs_t % spd) / float(spd)
        dow = (abs_t // spd) % 7
        # sin/cos harmonics + dow one-hot -> 4+7=11, broadcast over N
        cal = np.stack([
            np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod),
            np.sin(4 * np.pi * tod), np.cos(4 * np.pi * tod),
        ], axis=-1)  # B,T,4
        eye = np.eye(7, dtype=np.float32)[dow]  # B,T,7
        cal = np.concatenate([cal, eye], axis=-1).astype(np.float32)  # B,T,11
        cal = np.repeat(cal[:, None, :, :], series.shape[1], axis=1)  # B,N,T,11
        parts.append(cal)
    x = np.concatenate(parts, axis=-1).astype(np.float32)
    yn = (y - mu[None, :, None]) / sd[None, :, None]
    return x, y.astype(np.float32), yn.astype(np.float32)


def evaluate(model, arr, starts, mu, sd, T, H, spd, nbr_series, use_cal, device, batch=32):
    model.eval()
    acc = NPAcc(H)
    preds, ys = [], []
    with torch.no_grad():
        for i in range(0, len(starts), batch):
            x, y, _ = make_batch(arr, starts[i:i + batch], T, H, mu, sd, spd, nbr_series, use_cal)
            pred = model(torch.from_numpy(x).to(device)).cpu().numpy()
            pred = pred * sd[None, :, None] + mu[None, :, None]
            pred = np.maximum(pred, 0.0)
            acc.update(pred, y)
            preds.append(pred)
            ys.append(y)
    return acc.result(), np.concatenate(preds), np.concatenate(ys)


def train_one(series, backbone, variant, seed, cfg):
    T = cfg["T"]
    H = cfg["H"]
    spd = cfg["spd"]
    use_cal = "cal" in variant
    use_nbr = "nbr" in variant
    in_ch = 1 + (1 if use_nbr else 0) + (11 if use_cal else 0)

    set_seed(seed)
    device = torch.device("cpu")
    tr, va, te = split_series(series)
    hist_steps = len(tr)
    hist = tr[-hist_steps:]
    # For lookback T, training windows need absolute indices into full series
    # Use hist as relative array for training (same as official deep): windows inside hist
    mu, sd = node_scaler(hist)
    nbr_idx = knn_neighbors(hist, 8) if use_nbr else None
    # neighbour average series on full series (normalised with train mu/sd)
    z = (series - mu) / sd
    nbr_series = z[:, nbr_idx].mean(axis=2).astype(np.float32) if use_nbr else None
    # For train/val we operate on hist / va slices; need nbr on those slices too
    # Easier: always index into full series with absolute starts
    n_tr, n_va = len(tr), len(va)
    # absolute window starts (start of input window)
    # hist covers [0, n_tr); need start >= 0 and start+T+H-1 < n_tr for train
    # Align the FORECAST TARGETS with the official T=12 windows. window_starts counts from the
    # start of a split, so with a longer lookback the official target positions are
    # (split start + w + 12); the input window then starts T steps before that and may reach
    # back into the previous split (never before index 0).
    T0 = 12
    tr_starts_abs = window_starts(n_tr, T, H, 1)
    va_starts_abs = n_tr + window_starts(n_va, T0, H, cfg["val_stride"]) + T0 - T
    te_starts_abs = n_tr + n_va + window_starts(len(te), T0, H, cfg["eval_stride"]) + T0 - T
    assert va_starts_abs.min() >= 0 and te_starts_abs.min() >= 0

    if backbone == "lstm":
        model = AlignedLSTM(in_ch, cfg["deep_d"], H).to(device)
    else:
        model = AlignedGCRNN(in_ch, cfg["deep_d"], H).to(device)
    model.set_graph(build_adj(hist))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["deep_lr"], weight_decay=1e-5)
    rng = np.random.RandomState(seed)
    best, best_state, bad = float("inf"), None, 0
    hit_cap = True
    t0 = time.perf_counter()
    step = 0
    val_hist = []
    best_step = 0
    for step in range(1, cfg["deep_steps"] + 1):
        model.train()
        s = rng.choice(tr_starts_abs, size=cfg["deep_bs"], replace=len(tr_starts_abs) < cfg["deep_bs"])
        x, _, yn = make_batch(series, s, T, H, mu, sd, spd, nbr_series, use_cal)
        pred = model(torch.from_numpy(x).to(device))
        loss = F.l1_loss(pred, torch.from_numpy(yn).to(device))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if step % cfg["deep_eval_every"] == 0 or step == cfg["deep_steps"]:
            # val on va slice via absolute starts
            val_res, _, _ = evaluate(model, series, va_starts_abs, mu, sd, T, H, spd,
                                     nbr_series, use_cal, device, batch=cfg["eval_bs"])
            val = val_res["mae"]
            val_hist.append([step, float(val)])
            print(f"  step {step} val_mae={val:.4f} best={min(best,val):.4f} elapsed={time.perf_counter()-t0:.0f}s", flush=True)
            if val < best:
                best, bad, best_step = val, 0, step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["deep_patience"]:
                    hit_cap = False
                    break
    train_time = time.perf_counter() - t0
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        hit_cap = True
    model.load_state_dict(best_state)
    test_res, pred, y = evaluate(model, series, te_starts_abs, mu, sd, T, H, spd,
                                 nbr_series, use_cal, device, batch=cfg["eval_bs"])
    test_res.update(
        mae_val=best, train_time=train_time, steps_trained=step, hit_step_cap=hit_cap,
        n_params=int(sum(p.numel() for p in model.parameters())),
        in_ch=in_ch, T=T, use_cal=use_cal, use_nbr=use_nbr,
        best_step=best_step, val_history=val_hist, batch_size=cfg["deep_bs"],
    )
    return test_res, pred, y, best_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="PEMS04,PEMS08")
    ap.add_argument("--backbones", default="lstm,gcrnn")
    ap.add_argument("--variants", default="T288_cal,T288_cal_nbr,T288_flow")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--deep_steps", type=int, default=4000)
    ap.add_argument("--deep_d", type=int, default=64)
    ap.add_argument("--deep_bs", type=int, default=8)
    ap.add_argument("--deep_eval_every", type=int, default=100)
    ap.add_argument("--deep_patience", type=int, default=15)
    ap.add_argument("--data_dir", default="/workspace/classic_baselines/data")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    cfg = dict(
        H=12, spd=288, eval_stride=6, val_stride=3,
        deep_steps=a.deep_steps, deep_d=a.deep_d, deep_lr=1e-3, deep_bs=a.deep_bs,
        deep_eval_every=a.deep_eval_every, deep_patience=a.deep_patience, eval_bs=16,
    )
    done = done_keys()
    for ds in a.datasets.split(","):
        series = load_series(ds, a.data_dir)
        for variant in a.variants.split(","):
            T = 12 if variant.startswith("T12") else 288
            cfg = dict(cfg, T=T)
            for bb in a.backbones.split(","):
                for seed in [int(s) for s in a.seeds.split(",")]:
                    key = (ds, bb, variant, seed)
                    if key in done:
                        print("skip", key, flush=True)
                        continue
                    print(f"START {key} T={T}", flush=True)
                    res, pred, y, state = train_one(series, bb, variant, seed, cfg)
                    tag = f"{ds}_{bb}_{variant}_s{seed}"
                    torch.save(state, os.path.join(CKPT_DIR, tag + ".pt"))
                    np.savez_compressed(os.path.join(PRED_DIR, tag + ".npz"), pred=pred, Y=y)
                    rec = dict(kind="deep_align", dataset=ds, method=bb, variant=variant,
                               seed=seed, hist_steps=int(len(split_series(series)[0])), **res)
                    append(rec)


if __name__ == "__main__":
    main()
