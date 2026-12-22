"""One gradient-boosting model per horizon step (LightGBM if installed, else
scikit-learn's HistGradientBoostingRegressor)."""
import numpy as np


class GBMultiHorizon:
    def __init__(self, H, seed=0, n_estimators=400, lr=0.05, leaves=31):
        self.H, self.seed = H, seed
        self.n_estimators, self.lr, self.leaves = n_estimators, lr, leaves
        self.models = []
        self.n_trees = 0
        try:
            import lightgbm  # noqa: F401
            self.backend = "lightgbm"
        except ImportError:
            self.backend = "sklearn"

    def fit(self, X, Y, Xv, Yv):
        """Boosting models predict the RESIDUAL w.r.t. the last observed value
        (feature column 0 = most recent lag), which trees cannot otherwise
        represent well; predict() adds it back."""
        self.models, self.n_trees = [], 0
        Y = Y - X[:, :1]
        Yv = Yv - Xv[:, :1]
        for h in range(self.H):
            if self.backend == "lightgbm":
                import lightgbm as lgb
                m = lgb.LGBMRegressor(
                    objective="l1", n_estimators=self.n_estimators, learning_rate=self.lr,
                    num_leaves=self.leaves, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, random_state=self.seed, n_jobs=-1, verbose=-1)
                m.fit(X, Y[:, h], eval_set=[(Xv, Yv[:, h])],
                      callbacks=[lgb.early_stopping(30, verbose=False)])
                self.n_trees += int(m.booster_.num_trees())
            else:
                from sklearn.ensemble import HistGradientBoostingRegressor
                m = HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=self.n_estimators, learning_rate=self.lr,
                    max_leaf_nodes=self.leaves, early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=20, random_state=self.seed)
                m.fit(X, Y[:, h])
                self.n_trees += int(m.n_iter_)
            self.models.append(m)
        return self

    def predict(self, X):
        res = np.stack([m.predict(X) for m in self.models], axis=1).astype(np.float32)
        return res + X[:, :1]
