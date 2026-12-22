"""Ridge regression by accumulated normal equations (memory-safe, CPU only)."""
import numpy as np


class RidgeAcc:
    def __init__(self, n_features, H):
        self.XtX = np.zeros((n_features + 1, n_features + 1))
        self.Xty = np.zeros((n_features + 1, H))
        self.n = 0

    def add(self, X, Y):
        Xb = np.empty((X.shape[0], X.shape[1] + 1))
        Xb[:, :-1] = X
        Xb[:, -1] = 1.0
        self.XtX += Xb.T @ Xb
        self.Xty += Xb.T @ Y
        self.n += X.shape[0]

    def solve(self, lam):
        """lam is a per-sample penalty (the bias term is not penalised).
        Returns (W (F, H), b (H,)) as float32."""
        A = self.XtX.copy()
        idx = np.arange(A.shape[0] - 1)
        A[idx, idx] += max(lam, 1e-9) * self.n
        try:
            W = np.linalg.solve(A, self.Xty)
        except np.linalg.LinAlgError:
            W = np.linalg.lstsq(A, self.Xty, rcond=None)[0]
        return W[:-1].astype(np.float32), W[-1].astype(np.float32)
