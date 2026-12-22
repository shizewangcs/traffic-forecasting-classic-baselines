"""Numpy-only metrics and non-learned baselines."""
import numpy as np

from .data import get_batch


class NPAcc:
    """Numpy version of MetricAcc for the non-learned baselines."""

    def __init__(self, H):
        self.H = H
        self.abs = np.zeros(H)
        self.sq = np.zeros(H)
        self.ape = np.zeros(H)
        self.ape_n = np.zeros(H)
        self.n = 0

    def update(self, pred, y):
        err = (pred - y).astype(np.float64)
        yd = y.astype(np.float64)
        self.abs += np.abs(err).sum(axis=(0, 1))
        self.sq += (err ** 2).sum(axis=(0, 1))
        mask = (yd > 1.0).astype(np.float64)
        self.ape += (np.abs(err) / np.maximum(yd, 1.0) * mask).sum(axis=(0, 1))
        self.ape_n += mask.sum(axis=(0, 1))
        self.n += err.shape[0] * err.shape[1]

    def result(self):
        tot = self.n * self.H
        return {
            "mae": float(self.abs.sum() / tot),
            "rmse": float(np.sqrt(self.sq.sum() / tot)),
            "mape": float(self.ape.sum() / max(self.ape_n.sum(), 1.0) * 100),
            "mae_h": (self.abs / self.n).tolist(),
        }


def eval_persistence(series, starts, T, H, batch=256):
    """Forecast = last observed value, repeated."""
    acc = NPAcc(H)
    for i in range(0, len(starts), batch):
        x, y = get_batch(series, starts[i:i + batch], T, H)
        acc.update(np.repeat(x[:, :, -1:], H, axis=2), y)
    return acc.result()


def tod_table(hist, abs_start, spd):
    """Per-node mean by time of day (assumes the series starts at midnight and
    has `spd` samples per day). Time-of-day slots never seen get the node mean."""
    idx = (abs_start + np.arange(len(hist))) % spd
    tab = np.zeros((spd, hist.shape[1]), dtype=np.float64)
    np.add.at(tab, idx, hist)
    cnt = np.bincount(idx, minlength=spd)
    tab /= np.maximum(cnt, 1)[:, None]
    missing = cnt == 0
    if missing.any():
        tab[missing] = hist.mean(0)
    return tab.astype(np.float32)


def eval_hist_avg(series, starts, T, H, tab, abs_offset, spd, batch=256):
    """Forecast = historical mean for that time of day. `abs_offset` is the
    absolute index (in the full series) of series[0]."""
    acc = NPAcc(H)
    for i in range(0, len(starts), batch):
        s = np.asarray(starts[i:i + batch])
        _, y = get_batch(series, s, T, H)
        idx = (abs_offset + s[:, None] + T + np.arange(H)[None, :]) % spd  # (B, H)
        pred = tab[idx].transpose(0, 2, 1)  # (B, N, H)
        acc.update(pred, y)
    return acc.result()
