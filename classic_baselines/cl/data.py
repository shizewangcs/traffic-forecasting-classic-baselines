"""Data utilities (numpy only, no torch).

Series are arrays of shape (time, nodes). Batches are (B, N, T) inputs and
(B, N, H) targets.
"""
import os

import numpy as np


def resolve_path(name, data_dir="data"):
    if name.endswith(".npz") or name.endswith(".npy"):
        return name
    return os.path.join(data_dir, name + ".npz")


def load_series(name, data_dir="data", channel=0):
    """Load a PEMS-style file. `name` is e.g. 'PEMS04' (reads data/PEMS04.npz,
    key 'data' with shape (time, nodes, features)); channel 0 is traffic flow."""
    path = resolve_path(name, data_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Put the dataset file there (see README).")
    obj = np.load(path)
    arr = obj["data"] if hasattr(obj, "files") else obj
    if arr.ndim == 3:
        arr = arr[:, :, channel]
    return np.ascontiguousarray(arr.astype(np.float32))


def split_series(x, ratios=(0.6, 0.2, 0.2)):
    n = len(x)
    a = int(n * ratios[0])
    b = int(n * (ratios[0] + ratios[1]))
    return x[:a], x[a:b], x[b:]


def node_scaler(train, min_sd=1.0):
    """Per-node mean/std computed on the source training split."""
    mu = train.mean(0).astype(np.float32)
    sd = np.maximum(train.std(0), min_sd).astype(np.float32)
    return mu, sd


def window_starts(n_steps, T, H, stride=1, first=0):
    return np.arange(first, n_steps - T - H + 1, stride)


def get_batch(series, starts, T, H):
    starts = np.asarray(starts)
    ix = starts[:, None] + np.arange(T)[None, :]
    iy = starts[:, None] + T + np.arange(H)[None, :]
    x = series[ix].transpose(0, 2, 1)  # (B, N, T)
    y = series[iy].transpose(0, 2, 1)  # (B, N, H)
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


def build_adj(x, k=8):
    """Node-count-agnostic graph: k nearest neighbours by Pearson correlation of
    the given (time, nodes) series, symmetrised, self-loops, row-normalised."""
    n = x.shape[1]
    xs = (x - x.mean(0)) / (x.std(0) + 1e-6)
    c = (xs.T @ xs) / xs.shape[0]
    np.fill_diagonal(c, -np.inf)
    k = max(1, min(k, n - 1))
    idx = np.argpartition(-c, k - 1, axis=1)[:, :k]
    a = np.zeros((n, n), dtype=np.float32)
    a[np.arange(n)[:, None], idx] = 1.0
    a = np.maximum(a, a.T)
    a += np.eye(n, dtype=np.float32)
    a /= a.sum(1, keepdims=True)
    return a


def knn_neighbors(x, k=8):
    """Indices (N, k) of the k most correlated other nodes (Pearson correlation
    of the given (time, nodes) series), self excluded."""
    n = x.shape[1]
    xs = (x - x.mean(0)) / (x.std(0) + 1e-6)
    c = (xs.T @ xs) / xs.shape[0]
    np.fill_diagonal(c, -np.inf)
    k = max(1, min(k, n - 1))
    return np.argpartition(-c, k - 1, axis=1)[:, :k]
