"""Models behind one interface: fit(X, y) / predict(X) -> (mean, lower, upper) in ug/m3.

Learned models work on log1p(PM2.5). Random Forest and XGBoost get empirical prediction
intervals from validation residuals; GPR gives its own predictive uncertainty.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm

try:
    import xgboost as xgb
except ImportError:          # pragma: no cover
    xgb = None


class Baseline:
    """Persistence = latest reading before the cutoff; segment-hour = typical level for the
    place and time of day. Both read their value straight from the feature table."""
    kind = "baseline"

    def __init__(self, name: str, column: str):
        self.name, self.column = name, column
        self.interval_q = None

    def fit(self, X, y, **_):
        return self

    def predict(self, Xdf, M=None):
        v = Xdf[self.column].to_numpy(float)
        v = np.where(np.isnan(v), Xdf["seghour_te"].to_numpy(float), v)
        return v, None, None


def level(Xdf) -> np.ndarray:
    """Current overall level used as the reference: the 7-day device mean, or (with no recent
    history) the place's typical level for that time of day."""
    lv = Xdf["recent_mean_7d"].to_numpy(float)
    return np.where(np.isnan(lv), Xdf["seghour_te"].to_numpy(float), lv)


class LogModel:
    """Predicts log(PM2.5 / current level). A seasonal drift then shifts the reference level
    instead of pushing predictions outside the range the trees were trained on."""
    kind = "learned"

    def __init__(self, name, estimator, scale=False):
        self.name, self.est, self.scale = name, estimator, scale
        self.scaler = StandardScaler() if scale else None
        self.interval_q = None           # (low, high) log-residual quantiles, set from validation

    def fit(self, M, y, base, **kw):
        z = np.log1p(y) - np.log1p(base)
        self.z_range = (float(z.min()) - 0.5, float(z.max()) + 0.5)   # predictions kept near seen ratios
        if self.scaler is not None:
            M = self.scaler.fit_transform(M)
        if "eval_set" in kw:                                          # XGBoost early stopping
            (Mv, yv, bv), = kw.pop("eval_set")
            kw["eval_set"] = [(Mv, np.log1p(yv) - np.log1p(bv))]
        self.est.fit(M, z, **kw)
        return self

    def _predict_log(self, M):
        if self.scaler is not None:
            M = self.scaler.transform(M)
        return self.est.predict(M), None

    def predict(self, Xdf, M):
        mu, sd = self._predict_log(M)
        mu = np.clip(mu, *self.z_range) + np.log1p(level(Xdf))
        lo = hi = None
        if sd is not None:
            zq = norm.ppf(0.95)
            lo, hi = mu - zq * sd, mu + zq * sd
        elif self.interval_q is not None:
            lo, hi = mu + self.interval_q[0], mu + self.interval_q[1]
        f = lambda a: None if a is None else np.clip(np.expm1(a), 0, None)
        return f(mu), f(lo), f(hi)

    def calibrate_interval(self, Xdf_val, M_val, y_val, pi_level=0.90):
        mu, sd = self._predict_log(M_val)
        if sd is None:
            r = np.log1p(y_val) - (np.clip(mu, *self.z_range) + np.log1p(level(Xdf_val)))
            a = (1 - pi_level) / 2
            self.interval_q = (float(np.quantile(r, a)), float(np.quantile(r, 1 - a)))


class GPRModel(LogModel):
    """Gaussian process with a linear mean: a ridge regression on all training rows captures the
    trend, the GP (fitted on a spread subsample, as exact GPs are O(n^3)) models what the trend
    misses. Far from the training data it falls back to the trend instead of a flat average."""

    def __init__(self, name, estimator, max_rows=500):
        super().__init__(name, estimator, scale=True)
        self.max_rows = max_rows
        self.trend = Ridge(alpha=1.0)

    def fit(self, M, y, base, **kw):
        z = np.log1p(y) - np.log1p(base)
        self.z_range = (float(z.min()) - 0.5, float(z.max()) + 0.5)
        Ms = self.scaler.fit_transform(M)
        self.trend.fit(Ms, z)
        idx = spread_subsample(len(z), self.max_rows)
        with warnings.catch_warnings():           # kernel-bound warnings are expected and harmless here
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.est.fit(Ms[idx], z[idx] - self.trend.predict(Ms[idx]))
        return self

    def _predict_log(self, M):
        Ms = self.scaler.transform(M)
        r, sd = self.est.predict(Ms, return_std=True)
        return self.trend.predict(Ms) + r, sd


def make_rf(params, seed):
    return LogModel("Random Forest", RandomForestRegressor(random_state=seed, n_jobs=-1, **params))


def make_xgb(params, seed, n_trees, early_stop=None):
    if xgb is None:
        raise ImportError("xgboost is not installed")
    est = xgb.XGBRegressor(n_estimators=n_trees, tree_method="hist", random_state=seed, n_jobs=-1,
                           early_stopping_rounds=early_stop, **params)
    return LogModel("XGBoost", est)


def make_gpr(n_features, seed, max_rows=500):
    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(np.full(n_features, np.sqrt(n_features)), (1e-1, 1e3)) \
        + WhiteKernel(0.1, (1e-4, 1.0))
    return GPRModel("GPR", GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed,
                                                     n_restarts_optimizer=0), max_rows=max_rows)


def spread_subsample(n_rows: int, n: int) -> np.ndarray:
    """Evenly spaced row indices across the whole (time-ordered) training set."""
    if n_rows <= n:
        return np.arange(n_rows)
    return np.unique(np.linspace(0, n_rows - 1, n).round().astype(int))
