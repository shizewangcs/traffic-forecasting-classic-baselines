"""Supplementary convergence check: continue training a strong baseline from its saved
best-validation checkpoint beyond the 4000-step cap.

The original runs saved only model weights (no optimiser state), so the continuation
restarts Adam from the saved best weights and draws fresh random minibatches. It is NOT
an exact continuation of the original trajectory; it is labelled supplementary.
Same data protocol, batch size, lr, validation windows and early stopping as
run_strong_baselines.py. Writes only *_converge* files under revision_experiments/.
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
sys.path.insert(0, OUT)
sys.path.insert(0, "/workspace/classic_baselines")
import run_strong_baselines as sb  # noqa: E402
from cl.data import load_series, node_scaler, split_series, window_starts  # noqa: E402
from cl.metrics import NPAcc  # noqa: E402

RES = os.path.join(OUT, "strong_baselines_convergence_dec14.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--extra_steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ckpt", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    T, H, spd = 12, 12, 288
    ds, name, seed = a.dataset, a.model, a.seed
    tag = f"{ds}_{name}_s{seed}"
    ckpt = a.ckpt or os.path.join(OUT, "strong_baselines_ckpts", tag + ".pt")
    series = load_series(ds, "/workspace/classic_baselines/data")
    tr, va, te = split_series(series)
    n_tr, n_va = len(tr), len(va)
    mu, sd = node_scaler(tr)
    N = series.shape[1]
    model, _ = sb.build_model(name, N, T, H)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    tr_starts = window_starts(n_tr, T, H, 1)
    va_starts = n_tr + window_starts(n_va, T, H, 3)
    te_starts = n_tr + n_va + window_starts(len(te), T, H, 6)
    rng = np.random.RandomState(1000 + seed)

    def batch_xy(starts_batch):
        if name == "stid":
            x, y, yn = sb.make_windows(series, starts_batch, T, H, spd, mu, sd, with_time=True)
            return model(torch.from_numpy(x)), torch.from_numpy(yn), y
        x, y, yn = sb.make_windows(series, starts_batch, T, H, spd, mu, sd, with_time=False)
        if name == "agcrn":
            return model(torch.from_numpy(x).permute(0, 2, 1).unsqueeze(-1)), torch.from_numpy(yn), y
        ix = np.asarray(starts_batch)[:, None] + np.arange(T)[None, :]
        tod = np.repeat(((ix % spd) / float(spd)).astype(np.float32)[:, None, :], N, axis=1)
        return model(torch.from_numpy(np.stack([x, tod], axis=1))), torch.from_numpy(yn), y

    def validate():
        model.eval()
        acc = NPAcc(H)
        with torch.no_grad():
            for i in range(0, len(va_starts), a.eval_bs):
                p, _, y = batch_xy(va_starts[i:i + a.eval_bs])
                acc.update(np.maximum(p.numpy() * sd[None, :, None] + mu[None, :, None], 0.0), y)
        return acc.result()["mae"]

    t0 = time.perf_counter()
    best = validate()
    start_val = best
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_step, bad, hist, hit_cap = 0, 0, [[0, float(best)]], True
    print(f"START continuation {tag} from {ckpt} start_val={start_val:.4f}", flush=True)
    step = 0
    for step in range(1, a.extra_steps + 1):
        model.train()
        s = rng.choice(tr_starts, size=a.bs, replace=False)
        p, yn, _ = batch_xy(s)
        loss = F.l1_loss(p, yn)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if step % a.eval_every == 0 or step == a.extra_steps:
            val = validate()
            hist.append([step, float(val)])
            if val < best:
                best, bad, best_step = val, 0, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            print(f"  extra step {step} val_mae={val:.4f} best={best:.4f} bad={bad} elapsed={time.perf_counter()-t0:.0f}s", flush=True)
            if bad >= a.patience:
                hit_cap = False
                break
    model.load_state_dict(best_state)
    model.eval()
    acc = NPAcc(H)
    preds, ys = [], []
    with torch.no_grad():
        for i in range(0, len(te_starts), a.eval_bs):
            p, _, y = batch_xy(te_starts[i:i + a.eval_bs])
            p = np.maximum(p.numpy() * sd[None, :, None] + mu[None, :, None], 0.0)
            acc.update(p, y)
            preds.append(p)
            ys.append(y)
    res = acc.result()
    torch.save(best_state, os.path.join(OUT, "strong_baselines_ckpts", tag + "_converge.pt"))
    np.savez_compressed(os.path.join(OUT, "strong_baselines_predictions", tag + "_converge.npz"),
                        pred=np.concatenate(preds), Y=np.concatenate(ys))
    rec = dict(kind="supplementary_convergence_check", dataset=ds, method=name, seed=seed,
               start_checkpoint=ckpt, start_val_mae=float(start_val), mae_val=float(best),
               extra_steps_trained=step, best_extra_step=best_step, hit_step_cap=hit_cap,
               extra_step_cap=a.extra_steps, eval_every=a.eval_every, patience=a.patience,
               batch_size=a.bs, optimiser="Adam restarted (optimiser state not saved)",
               train_time=time.perf_counter() - t0, val_history=hist, **res)
    with open(RES, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"DONE {tag} MAE={res['mae']:.3f} RMSE={res['rmse']:.3f} val={best:.3f} start_val={start_val:.3f} "
          f"extra_steps={step} best_extra_step={best_step} hit_cap={hit_cap}", flush=True)


if __name__ == "__main__":
    main()
