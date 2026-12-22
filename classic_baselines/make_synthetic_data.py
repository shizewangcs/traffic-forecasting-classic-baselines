"""Create one tiny synthetic sensor network
so you can smoke-test the whole pipeline in a few minutes:

    python make_synthetic_data.py && python run_grid.py --smoke
"""
import os

import numpy as np


def make(n_nodes, n_steps, seed, scale, phase, noise):
    rng = np.random.RandomState(seed)
    t = np.arange(n_steps)
    day = 288
    base = rng.uniform(0.5, 1.5, n_nodes) * scale
    ph = rng.uniform(-0.5, 0.5, n_nodes) + phase
    x = np.zeros((n_steps, n_nodes), dtype=np.float32)
    for i in range(n_nodes):
        daily = 1 + 0.6 * np.sin(2 * np.pi * t / day + ph[i]) \
                  + 0.2 * np.sin(4 * np.pi * t / day + ph[i])
        weekly = 1 + 0.2 * np.sin(2 * np.pi * t / (7 * day))
        ar = np.zeros(n_steps)
        e = rng.randn(n_steps) * noise
        for k in range(1, n_steps):
            ar[k] = 0.8 * ar[k - 1] + e[k]
        x[:, i] = np.maximum(base[i] * daily * weekly * (1 + 0.1 * ar), 0)
    return x[:, :, None]


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    np.savez("data/SYN_A.npz", data=make(40, 4000, 0, 200.0, 0.0, 0.3))

    print("wrote data/SYN_A.npz")
