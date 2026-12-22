"""Feature construction for the linear and gradient-boosting models.

All models share parameters across nodes. Every node is normalised with the
mean/std of the TRAINING budget; features for row (window i, node j) are
laid out as rows i*N + j.
"""
import numpy as np

PRESETS = {
    "L12":     dict(lags=12,  time=False, spatial=False),
    "L12_T":   dict(lags=12,  time=True,  spatial=False),
    "L12_S":   dict(lags=12,  time=False, spatial=True),
    "L12_TS":  dict(lags=12,  time=True,  spatial=True),
    "L36_TS":  dict(lags=36,  time=True,  spatial=True),
    "L144_TS": dict(lags=144, time=True,  spatial=True),
    "L288_TS": dict(lags=288, time=True,  spatial=True),
}
SPATIAL_LAGS = 12
N_TIME_FEATURES = 4 + 7  # sin/cos of 2 harmonics + day-of-week one-hot


class FeatureBuilder:
    def __init__(self, series, mu, sd, nbr, spd, H, preset):
        self.z = ((series - mu) / sd).astype(np.float32)
        self.series = series
        self.mu, self.sd = mu.astype(np.float32), sd.astype(np.float32)
        self.N = series.shape[1]
        self.spd, self.H = spd, H
        self.L, self.time, self.spatial = preset["lags"], preset["time"], preset["spatial"]
        self.zn = self.z[:, nbr].mean(axis=2).astype(np.float32) if self.spatial else None
        self.n_features = (self.L + (SPATIAL_LAGS if self.spatial else 0)
                           + (N_TIME_FEATURES if self.time else 0))

    def make(self, e):
        """e: absolute indices of the forecast origin (last observed step).
        Returns X (w*N, F) float32, Y (w*N, H) normalised targets, y_raw (w, N, H)."""
        e = np.asarray(e)
        w, N, H = len(e), self.N, self.H
        parts = [self.z[e[:, None] - np.arange(self.L)[None, :]].transpose(0, 2, 1)]
        if self.spatial:
            parts.append(self.zn[e[:, None] - np.arange(SPATIAL_LAGS)[None, :]].transpose(0, 2, 1))
        if self.time:
            tod = (e % self.spd) / self.spd
            dow = (e // self.spd) % 7
            t = np.stack([np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod),
                          np.sin(4 * np.pi * tod), np.cos(4 * np.pi * tod)], axis=1)
            tt = np.concatenate([t, np.eye(7)[dow]], axis=1).astype(np.float32)
            parts.append(np.repeat(tt[:, None, :], N, axis=1))
        X = np.concatenate(parts, axis=2).reshape(w * N, -1).astype(np.float32)
        iy = e[:, None] + 1 + np.arange(H)[None, :]
        Y = self.z[iy].transpose(0, 2, 1).reshape(w * N, H)
        y_raw = self.series[iy].transpose(0, 2, 1)
        return X, Y, y_raw
