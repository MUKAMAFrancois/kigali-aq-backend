"""The thesis's candidate models behind one interface: predict(X, M) -> (mean, lower, upper) in ug/m3.

  Persistence   the latest reading before the cutoff (the baseline every model must beat)
  XGBoost       gradient-boosted trees on the feature table
  SVR           support vector regression, RBF kernel, on the same features
  GPR           Gaussian process regression; its own predictive uncertainty
  SARIMAX       seasonal ARIMA with calendar regressors, on an hourly city-level series
  BSTS          structural time series (level + daily cycle + calendar regressors), same series

The feature-table models (XGBoost, SVR, GPR) predict log(PM2.5 / current level), with the
7-day device mean as the level, so a seasonal drift moves the reference rather than pushing
predictions outside what was trained on. XGBoost and SVR get empirical intervals from
validation residuals.

The two time-series models cannot read a feature table: they forecast a regular series. Each
pass is divided by its road segment's typical level and averaged per hour, giving one
location-free hourly series for the city; nights, when the device does not ride, are gaps the
Kalman filter carries the state through. A forecast for a pass is the series forecast from the
cutoff to the target hour, multiplied back by the target segment's typical level. Both are
fitted once per training period and serve every horizon.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    import xgboost as xgb
except ImportError:          # pragma: no cover
    xgb = None

Z_QUANTILES = (0.005, 0.995)     # learned ratios are kept inside what training actually showed
TS_EXOG = ["weekend", "rush"]    # calendar regressors, known in advance for any target time
TS_MAX_STEPS = 24 * 14           # a forecast more than two weeks past the last data is the mean anyway


class Baseline:
    """Persistence: the latest reading before the cutoff, or, with no reading at all, the
    place's typical level for that time of day."""
    kind = "baseline"

    def __init__(self, name: str = "Persistence", column: str = "last_value"):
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


def _zq(pi_level: float) -> float:
    return float(norm.ppf(1 - (1 - pi_level) / 2))


class LogModel:
    """Predicts log(PM2.5 / current level). A seasonal drift then shifts the reference level
    instead of pushing predictions outside the range the model was trained on."""
    kind = "learned"

    def __init__(self, name, estimator, scale=False, max_rows=None):
        self.name, self.est, self.scale, self.max_rows = name, estimator, scale, max_rows
        self.scaler = StandardScaler() if scale else None
        self.interval_q = None           # (low, high) log-residual quantiles, set from validation
        self.pi_level = 0.95

    def _target(self, y, base):
        z = np.log1p(y) - np.log1p(base)
        self.z_range = tuple(float(v) for v in np.quantile(z, Z_QUANTILES))
        return z

    def fit(self, M, y, base, **kw):
        z = self._target(y, base)
        if self.max_rows and len(z) > self.max_rows:          # kernel methods: a spread subsample
            idx = spread_subsample(len(z), self.max_rows)
            M, z = M[idx], z[idx]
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
        mu = np.clip(mu, *getattr(self, "z_range", (-np.inf, np.inf))) + np.log1p(level(Xdf))
        lo = hi = None
        if sd is not None:
            zq = _zq(getattr(self, "pi_level", 0.90))       # models saved before 95% intervals used 90%
            lo, hi = mu - zq * sd, mu + zq * sd
        elif self.interval_q is not None:
            lo, hi = mu + self.interval_q[0], mu + self.interval_q[1]
        f = lambda a: None if a is None else np.clip(np.expm1(a), 0, None)
        return f(mu), f(lo), f(hi)

    def calibrate_interval(self, Xdf_val, M_val, y_val, pi_level=0.95):
        self.pi_level = pi_level
        mu, sd = self._predict_log(M_val)
        if sd is None:
            r = np.log1p(y_val) - (np.clip(mu, *self.z_range) + np.log1p(level(Xdf_val)))
            a = (1 - pi_level) / 2
            self.interval_q = (float(np.quantile(r, a)), float(np.quantile(r, 1 - a)))


class GPRModel(LogModel):
    """Gaussian process with a constant mean, fitted on a spread subsample (exact GPs are
    O(n^3)). Away from the training data it returns to the average ratio with a wide interval.
    An earlier version added a linear trend underneath, which extrapolated without limit at
    night-time hours the device never measures and produced forecasts of 90-110 ug/m3."""

    def __init__(self, name, estimator, max_rows=500):
        super().__init__(name, estimator, scale=True, max_rows=max_rows)

    def fit(self, M, y, base, **kw):
        z = self._target(y, base)
        Ms = self.scaler.fit_transform(M)
        idx = spread_subsample(len(z), self.max_rows)
        with warnings.catch_warnings():           # kernel-bound warnings are expected and harmless here
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.est.fit(Ms[idx], z[idx])
        return self

    def _predict_log(self, M):
        return self.est.predict(self.scaler.transform(M), return_std=True)


# ------------------------------------------------------------------------- time-series models
def unix_seconds(t) -> np.ndarray:
    from .features import unix_seconds as us
    return us(t)


def _seg_levels(enc, segments) -> np.ndarray:
    get = (lambda n: enc[n]) if isinstance(enc, dict) else (lambda n: getattr(enc, n))
    g, seg = get("global_mean"), get("seg")
    return np.array([seg.get(s, g) for s in segments], float)


def pass_ratios(passes: pd.DataFrame, enc) -> pd.Series:
    """log(PM2.5) of each pass relative to its segment's typical level, indexed by pass time."""
    z = np.log1p(passes["pm25"].to_numpy(float)) - np.log1p(_seg_levels(enc, passes["segment_id"].to_numpy()))
    return pd.Series(z, index=pd.DatetimeIndex(pd.to_datetime(passes["time"], utc=True)))


def hourly_series(passes: pd.DataFrame, enc) -> pd.Series:
    """The location-free city series: mean pass ratio per UTC hour, on a regular hourly grid
    with NaN where nothing was measured (nights, days off, outages)."""
    z = pass_ratios(passes, enc)
    if z.empty:
        return pd.Series(dtype=float)
    s = z.groupby(z.index.floor("h")).mean()
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h", tz="UTC"))


def calendar_exog(index, tz: str) -> pd.DataFrame:
    from .features import time_features
    tf = time_features(pd.DatetimeIndex(index), tz)
    return tf[TS_EXOG].astype(float).reset_index(drop=True)


class StateSpaceTS:
    """SARIMAX or a structural time-series model on the hourly city series (see module doc).

    Only the estimated parameters are kept, not the statsmodels results object: at serving time
    the model is rebuilt on the device's recent series and run through the Kalman filter with
    those parameters (bind), so the pickled bundle stays small and version-tolerant."""
    kind = "ts"

    def __init__(self, name: str, spec: dict, tz: str = "Africa/Kigali", maxiter: int = 200):
        self.name, self.spec, self.tz, self.maxiter = name, dict(spec), tz, maxiter
        self.params = None
        self.pi_level = 0.95
        self.interval_q = None
        self._state = None

    # -- model ----------------------------------------------------------------------------
    def _model(self, series: pd.Series, with_exog: bool = True):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        from statsmodels.tsa.statespace.structural import UnobservedComponents
        exog = calendar_exog(series.index, self.tz) if with_exog else None   # named columns -> named coefficients
        y = pd.Series(series.to_numpy(float))
        if self.name == "SARIMAX":
            return SARIMAX(y, exog=exog, order=tuple(self.spec["order"]),
                           seasonal_order=tuple(self.spec["seasonal_order"]), trend="c",
                           enforce_stationarity=True, enforce_invertibility=False)
        return UnobservedComponents(y, exog=exog, level=self.spec["level"],
                                    freq_seasonal=[{"period": 24, "harmonics": int(self.spec["harmonics"])}])

    def fit(self, passes: pd.DataFrame, enc, **_):
        series = hourly_series(passes, enc)
        series = series.loc[series.first_valid_index():series.last_valid_index()]
        z = pass_ratios(passes, enc)
        self.z_range = tuple(float(v) for v in np.quantile(z, Z_QUANTILES))
        # The series is an hourly mean; one pass scatters around it. That scatter is added to
        # the model's own forecast variance, or the interval would describe the hour, not the pass.
        hour_mean = z.groupby(z.index.floor("h")).transform("mean")
        self.pass_var = float(np.var(z - hour_mean))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = self._model(series).fit(disp=False, maxiter=self.maxiter)
        self.params = np.asarray(res.params, float)
        self.param_names = list(res.model.param_names)
        self.loglike = float(res.llf)
        self.aic = float(res.aic)
        self.bic = float(res.bic)
        return self

    def bind(self, passes: pd.DataFrame, enc):
        """Run the Kalman filter over a series (training history, or a device's recent passes)
        with the fitted parameters; predict() then forecasts from any cutoff inside it."""
        series = hourly_series(passes, enc)
        if series.empty or series.notna().sum() == 0:
            self._state = None
            return self
        series = series.loc[series.first_valid_index():]
        beta_idx = [i for col in TS_EXOG for i, n in enumerate(self.param_names) if n == col or n == f"beta.{col}"]
        if len(beta_idx) != len(TS_EXOG):
            raise RuntimeError(f"{self.name}: calendar coefficients not found among {self.param_names}")
        self._beta = self.params[beta_idx]
        # The calendar effect enters only the observation, so filtering y - x.beta with the same
        # model minus its regressors gives the same states. Doing it this way matters live: a
        # few hours of a device's series can have a constant calendar column (all weekday, all
        # rush hour), which statsmodels refuses next to SARIMAX's constant.
        resid = series - calendar_exog(series.index, self.tz)[TS_EXOG].to_numpy() @ self._beta
        rest = np.delete(self.params, beta_idx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fr = self._model(resid, with_exog=False).filter(rest).filter_results
        last = lambda a: a[..., -1] if a.ndim == 3 else a
        R, Q = last(fr.selection), last(fr.state_cov)
        self._state = {
            "start_h": int(unix_seconds([series.index[0]])[0] // 3600),
            "a": np.asarray(fr.filtered_state).T,                         # (nobs, k)
            "P": np.moveaxis(np.asarray(fr.filtered_state_cov), -1, 0),   # (nobs, k, k)
            "Z": last(fr.design)[0], "T": last(fr.transition),
            "c": fr.state_intercept[:, -1] if fr.state_intercept.ndim == 2 else fr.state_intercept,
            "RQR": R @ Q @ R.T, "H": float(last(fr.obs_cov)[0, 0]),
        }
        self._steps = {}
        return self

    def _step(self, k: int):
        """T^k, the summed state intercept and the summed state noise over k steps."""
        if k not in self._steps:
            s = self._state
            Tk, ck, Qk = np.eye(len(s["c"])), np.zeros(len(s["c"])), np.zeros_like(s["T"])
            for _ in range(k):
                ck = s["T"] @ ck + s["c"]
                Qk = s["T"] @ Qk @ s["T"].T + s["RQR"]
                Tk = s["T"] @ Tk
            self._steps[k] = (Tk, ck, Qk)
        return self._steps[k]

    def predict(self, Xdf, M=None):
        base = np.log1p(Xdf["seg_te"].to_numpy(float))
        n = len(Xdf)
        mu, var = np.zeros(n), np.full(n, np.nan)
        s = self._state
        if s is not None:
            cut_h = Xdf["_cutoff_s"].to_numpy(np.int64) // 3600 - 1     # last hour fully before the cutoff
            tgt_h = Xdf["_target_s"].to_numpy(np.int64) // 3600
            nobs = len(s["a"])
            i = np.clip(cut_h - s["start_h"], -1, nobs - 1)            # -1: the series starts after the cutoff
            k = np.clip(tgt_h - (s["start_h"] + i), 1, TS_MAX_STEPS)
            x = calendar_exog(pd.to_datetime(Xdf["_target_s"].to_numpy(np.int64), unit="s", utc=True),
                              self.tz)[TS_EXOG].to_numpy()
            for kk in np.unique(k[i >= 0]):
                rows = np.where((k == kk) & (i >= 0))[0]
                Tk, ck, Qk = self._step(int(kk))
                ZT = s["Z"] @ Tk
                a, P = s["a"][i[rows]], s["P"][i[rows]]
                mu[rows] = a @ ZT + s["Z"] @ ck + x[rows] @ self._beta
                var[rows] = np.einsum("j,njk,k->n", ZT, P, ZT) + s["Z"] @ Qk @ s["Z"] + s["H"]
        # no history before the cutoff: the segment's typical level, with the training spread
        # (z_range holds the 0.5 and 99.5% quantiles of the training ratios: about +-2.58 sd)
        z_sd = (self.z_range[1] - self.z_range[0]) / (2 * _zq(0.99))
        var = np.where(np.isnan(var), max(z_sd ** 2 - self.pass_var, 0.0), var)
        z = np.clip(mu, *self.z_range)
        sd = np.sqrt(var + self.pass_var)
        zq = _zq(self.pi_level)
        f = lambda a: np.clip(np.expm1(a + base), 0, None)
        return f(z), f(z - zq * sd), f(z + zq * sd)

    def calibrate_interval(self, Xdf_val=None, M_val=None, y_val=None, pi_level=0.95):
        self.pi_level = pi_level                                   # model-based: nothing to estimate

    def __getstate__(self):                                        # never pickle a bound series
        d = dict(self.__dict__)
        d["_state"], d["_steps"] = None, {}
        return d


# ------------------------------------------------------------------------------- factories
def make_xgb(params, seed, n_trees, early_stop=None):
    if xgb is None:
        raise ImportError("xgboost is not installed")
    est = xgb.XGBRegressor(n_estimators=n_trees, tree_method="hist", random_state=seed, n_jobs=-1,
                           early_stopping_rounds=early_stop, **params)
    return LogModel("XGBoost", est)


def make_svr(params, max_rows=6000):
    return LogModel("SVR", SVR(kernel="rbf", **params), scale=True, max_rows=max_rows)


def make_gpr(n_features, seed, max_rows=500):
    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(np.full(n_features, np.sqrt(n_features)), (1e-1, 1e3)) \
        + WhiteKernel(0.1, (1e-4, 1.0))
    return GPRModel("GPR", GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed,
                                                     n_restarts_optimizer=0), max_rows=max_rows)


def make_ts(name, spec, tz, maxiter=200):
    return StateSpaceTS(name, spec, tz, maxiter)


def spread_subsample(n_rows: int, n: int) -> np.ndarray:
    """Evenly spaced row indices across the whole (time-ordered) training set."""
    if n_rows <= n:
        return np.arange(n_rows)
    return np.unique(np.linspace(0, n_rows - 1, n).round().astype(int))
