"""REMA reference stations (Rwanda Environment Management Authority, hourly, 2024).

Two uses in the thesis (Chapter Four):

  distribution   the mobile device's PM2.5 against the stations': n, mean, median, sd,
                 variance, quantiles, skewness, excess kurtosis, WHO / AQI shares, a two-sample
                 Kolmogorov-Smirnov and Mann-Whitney test, and the plots (histogram, box, ECDF,
                 Q-Q, daily cycle). distribution_stats / distribution_tests / plot_distributions
  forecasting    the same candidates (SARIMAX, XGBoost, SVR, BSTS, GPR against persistence), the
                 same chronological 70 / 15 / 15 split by whole local days, the same tuning grids,
                 selection order and metrics, run on the stations' hourly series. forecast()
                 returns results shaped like train.run_horizon's, so pipeline.metrics_table and
                 the report tables work on them unchanged.

A station plays the part a road segment plays for the mobile device: its typical level (mean,
and mean per local hour, over the fitting period) is the encoding, and the time-series models
forecast the location-free hourly series of station ratios, scaled back to each station.

The workbook holds one sheet per station, a `Date` column and pollutant columns (PM25, PM10,
NO2, SO2, CO, O3). Its timestamps are taken as Kigali local time and converted to UTC.
"""
from __future__ import annotations

import json
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

from .evaluate import ALERT_PM25, BASELINE, aqi_report, regression_metrics
from .features import time_features, unix_seconds
from .models import Baseline, level, make_gpr, make_svr, make_ts, make_xgb

KIGALI_STATIONS = ("Gacuriro", "Gikondo_Mburabuturo", "Jali", "Mont Kigali", "Rusororo")
COLUMNS = {"PM25": "pm25", "PM10": "pm10", "NO2": "no2", "SO2": "so2", "CO": "co", "O3": "o3"}
WHO_24H_PM25 = 15.0
MODELS = ["SARIMAX", "XGBoost", "SVR", "BSTS", "GPR"]
TS_MODELS = {"SARIMAX", "BSTS"}
FEATURES = ["last_value", "lag_1h", "lag_2h", "same_hour_yesterday", "mean_3h", "mean_24h", "std_24h",
            "recent_mean_7d", "seg_te", "seghour_te", "hour_sin", "hour_cos", "dow", "weekend", "rush",
            "rainy_season", "horizon_h"]
LOG_FEATURES = ["last_value", "lag_1h", "lag_2h", "same_hour_yesterday", "mean_3h", "mean_24h",
                "recent_mean_7d", "seg_te", "seghour_te"]


# ------------------------------------------------------------------------------------ load
def load_rema(path, stations=KIGALI_STATIONS, tz: str = "Africa/Kigali") -> pd.DataFrame:
    """Long table: station, time (UTC), pm25, pm10, no2, so2, co, o3. `stations=None`: all sheets.
    Non-positive PM2.5 is dropped; duplicate hours are averaged."""
    xl = pd.ExcelFile(path)
    names = {s.strip(): s for s in xl.sheet_names}
    wanted = list(names) if stations is None else [s for s in stations if s in names]
    missing = [] if stations is None else [s for s in stations if s not in names]
    if missing:
        warnings.warn(f"REMA stations not in the workbook: {missing}")
    frames = []
    for s in wanted:
        d = pd.read_excel(xl, names[s])
        d = d[["Date"] + [c for c in COLUMNS if c in d.columns]].rename(columns=COLUMNS)
        d["time"] = pd.to_datetime(d.pop("Date")).dt.tz_localize(tz).dt.tz_convert("UTC").dt.floor("h")
        d["station"] = s
        frames.append(d)
    r = pd.concat(frames, ignore_index=True)
    r = r[r["pm25"] > 0] if "pm25" in r else r
    r = r.groupby(["station", "time"], as_index=False).mean(numeric_only=True)
    return r.sort_values(["station", "time"]).reset_index(drop=True)


def clean(rema: pd.DataFrame, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The device's PM quality-control rules applied to the stations: PM2.5 inside
    cfg.ranges["pm25"] (the workbook holds export glitches up to 1e12 ug/m3) and not above PM10
    by more than cfg.pm_ratio_tol. Returns the kept rows and a table of what was removed."""
    lo, hi = cfg.ranges["pm25"]
    out_range = ~((rema["pm25"] > lo) & (rema["pm25"] <= hi))
    inverted = (~out_range) & (rema["pm25"] > rema["pm10"] * cfg.pm_ratio_tol) if "pm10" in rema else out_range & False
    t = pd.DataFrame({"station": rema["station"], "out_of_range": out_range, "pm25_above_pm10": inverted})
    q = t.groupby("station").agg(hours=("out_of_range", "size"), out_of_range=("out_of_range", "sum"),
                                 pm25_above_pm10=("pm25_above_pm10", "sum"))
    q["kept"] = q["hours"] - q["out_of_range"] - q["pm25_above_pm10"]
    q["removed_pct"] = (100 * (1 - q["kept"] / q["hours"])).round(2)
    q.loc["All"] = q.sum(numeric_only=True)
    q.loc["All", "removed_pct"] = round(100 * (1 - q.loc["All", "kept"] / q.loc["All", "hours"]), 2)
    return rema[~(out_range | inverted)].reset_index(drop=True), q.reset_index()


def station_summary(rema: pd.DataFrame, tz: str = "Africa/Kigali") -> pd.DataFrame:
    rows = []
    for s, d in rema.groupby("station"):
        hours = int((d["time"].max() - d["time"].min()) / pd.Timedelta(hours=1)) + 1
        rows.append({"station": s, "from": d["time"].min().tz_convert(tz).strftime("%Y-%m-%d"),
                     "to": d["time"].max().tz_convert(tz).strftime("%Y-%m-%d"),
                     "hours": len(d), "completeness_pct": 100 * len(d) / hours,
                     "pm25_mean": d["pm25"].mean(), "pm25_median": d["pm25"].median(),
                     "pollutants": ", ".join(c for c in COLUMNS.values() if c in d and d[c].notna().any())})
    return pd.DataFrame(rows).round(2)


# ---------------------------------------------------------------------------- distribution
def device_hourly(prep) -> pd.Series:
    """The device's valid PM2.5 readings averaged per UTC hour (comparable with hourly stations)."""
    from .report import valid_readings
    d = valid_readings(prep).dropna(subset=["pm25"])
    return d.groupby(d["event_time"].dt.floor("h"))["pm25"].mean().rename("pm25")


def station_hourly(rema: pd.DataFrame, months=None, pooled: bool = True) -> dict:
    """{name: hourly PM2.5 series}. `months`: keep only these calendar months (e.g. the
    device's collection months). Pooled: all stations as one sample, else one per station."""
    r = rema if months is None else rema[rema["time"].dt.month.isin(list(months))]
    if pooled:
        return {"REMA stations": r.set_index("time")["pm25"]}
    return {s: d.set_index("time")["pm25"] for s, d in r.groupby("station")}


def distribution_stats(samples: dict) -> pd.DataFrame:
    """One row per sample. Skewness and excess kurtosis (Fisher; 0 for a normal distribution)
    are the bias-corrected sample estimates."""
    rows = []
    for name, s in samples.items():
        x = pd.Series(s, dtype=float).dropna().to_numpy()
        q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
        rows.append({"sample": name, "n": len(x), "mean": x.mean(), "median": q[2], "std": x.std(ddof=1),
                     "variance": x.var(ddof=1), "cv_pct": 100 * x.std(ddof=1) / x.mean(), "min": x.min(),
                     "p5": q[0], "p25": q[1], "p75": q[3], "p95": q[4], "max": x.max(), "IQR": q[3] - q[1],
                     "skewness": stats.skew(x, bias=False), "kurtosis_excess": stats.kurtosis(x, fisher=True, bias=False),
                     "pct_above_WHO_15": 100 * np.mean(x > WHO_24H_PM25),
                     "pct_at_or_above_35_5": 100 * np.mean(np.floor(x * 10) / 10 >= ALERT_PM25)})
    return pd.DataFrame(rows).set_index("sample")


def distribution_tests(samples: dict, reference: str) -> pd.DataFrame:
    """Every sample against `reference`: two-sample Kolmogorov-Smirnov (shape) and Mann-Whitney U
    (location). With thousands of hours almost any difference is 'significant': read the
    statistics (KS D, the difference of medians) as effect sizes, not just the p-values."""
    a = pd.Series(samples[reference], dtype=float).dropna().to_numpy()
    rows = []
    for name, s in samples.items():
        if name == reference:
            continue
        b = pd.Series(s, dtype=float).dropna().to_numpy()
        ks = stats.ks_2samp(a, b)
        mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"reference": reference, "sample": name, "KS_D": ks.statistic, "KS_p": ks.pvalue,
                     "MannWhitney_U": mw.statistic, "MannWhitney_p": mw.pvalue,
                     "median_difference": float(np.median(a) - np.median(b)),
                     "mean_ratio": float(a.mean() / b.mean())})
    return pd.DataFrame(rows)


def plot_distributions(samples: dict, title: str = "PM2.5 distribution"):
    """Histogram (density), box plot, ECDF and Q-Q (each sample's quantiles against the first's)."""
    import matplotlib.pyplot as plt
    names = list(samples)
    xs = [pd.Series(samples[n], dtype=float).dropna().to_numpy() for n in names]
    top = np.quantile(np.concatenate(xs), 0.995)
    bins = np.linspace(0, top, 60)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for n, x in zip(names, xs):
        ax[0, 0].hist(np.clip(x, 0, top), bins=bins, density=True, histtype="step", lw=1.6, label=f"{n} (n={len(x):,})")
    ax[0, 0].axvline(WHO_24H_PM25, color="#c62828", ls="--", lw=1, label="WHO 24-h guideline")
    ax[0, 0].set_xlabel("PM2.5 (µg/m³)"); ax[0, 0].set_ylabel("density"); ax[0, 0].legend(fontsize=8)
    ax[0, 0].set_title("Histogram (top 0.5% clipped)")
    ax[0, 1].boxplot(xs, showfliers=False)
    ax[0, 1].set_xticks(range(1, len(names) + 1), names, rotation=20, ha="right")
    ax[0, 1].axhline(WHO_24H_PM25, color="#c62828", ls="--", lw=1)
    ax[0, 1].set_ylabel("PM2.5 (µg/m³)"); ax[0, 1].set_title("Box plot (whiskers 1.5 IQR, outliers hidden)")
    for n, x in zip(names, xs):
        s = np.sort(x)
        ax[1, 0].plot(s, np.arange(1, len(s) + 1) / len(s), lw=1.5, label=n)
    ax[1, 0].set_xlim(0, top); ax[1, 0].set_xlabel("PM2.5 (µg/m³)"); ax[1, 0].set_ylabel("cumulative share")
    ax[1, 0].set_title("Empirical CDF"); ax[1, 0].legend(fontsize=8)
    p = np.linspace(0.01, 0.99, 99)
    q0 = np.quantile(xs[0], p)
    for n, x in zip(names[1:], xs[1:]):
        ax[1, 1].plot(q0, np.quantile(x, p), ".", ms=4, label=n)
    lim = [0, max(q0.max(), max(np.quantile(x, 0.99) for x in xs))]
    ax[1, 1].plot(lim, lim, "k--", lw=1)
    ax[1, 1].set_xlabel(f"{names[0]} quantile (µg/m³)"); ax[1, 1].set_ylabel("quantile (µg/m³)")
    ax[1, 1].set_title("Q-Q plot (1st-99th percentile)"); ax[1, 1].legend(fontsize=8)
    fig.suptitle(title); fig.tight_layout()
    return fig


def plot_daily_cycle(samples: dict, tz: str = "Africa/Kigali", title: str = "Mean PM2.5 by hour of day"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4))
    for n, s in samples.items():
        s = pd.Series(s, dtype=float).dropna()
        hr = s.index.tz_convert(tz).hour
        g = s.groupby(hr).agg(["mean", "count"])
        ax.plot(g.index, g["mean"], marker="o", ms=3, label=n)
    ax.axhline(WHO_24H_PM25, color="#c62828", ls="--", lw=1)
    ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("hour of day (local)"); ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title(title); ax.legend(fontsize=8)
    return fig


# ------------------------------------------------------------------------------ forecasting
def _splits(times: pd.DatetimeIndex, cfg) -> np.ndarray:
    """70 / 15 / 15 of the days, chronological, cut on whole local days (by target time)."""
    days = pd.DatetimeIndex(times).tz_convert(cfg.timezone).normalize()
    u = days.unique().sort_values()
    n_tr, n_va = int(round(cfg.train_frac * len(u))), int(round(cfg.val_frac * len(u)))
    lab = np.where(days < u[n_tr], "train", np.where(days < u[min(n_tr + n_va, len(u) - 1)], "val", "test"))
    return lab


def _encodings(P: pd.DataFrame, tz: str):
    """Station level and station x local-hour level over the fitting period (the station's
    'segment' encodings). With thousands of hours per station one hour's own weight is negligible."""
    g = float(P["pm25"].mean())
    seg = P.groupby("segment_id")["pm25"].mean().to_dict()
    hr = P["time"].dt.tz_convert(tz).dt.hour
    sh = P.groupby([P["segment_id"], hr])["pm25"].mean().to_dict()
    return SimpleNamespace(global_mean=g, seg=seg, seghour=sh)


def _examples(W: pd.DataFrame, h: int, tz: str) -> pd.DataFrame:
    """Every (station, origin) with a value at the origin and at origin + h. The origin's own
    hour is the last one known: the cutoff is its end."""
    rows = []
    for s in W.columns:
        y = W[s]
        f = pd.DataFrame({"time": W.index + pd.Timedelta(hours=h), "y": y.shift(-h).to_numpy(),
                          "last_value": y.to_numpy(), "lag_1h": y.shift(1).to_numpy(),
                          "lag_2h": y.shift(2).to_numpy(), "same_hour_yesterday": y.shift(24 - h).to_numpy(),
                          "mean_3h": y.rolling(3, min_periods=1).mean().to_numpy(),
                          "mean_24h": y.rolling(24, min_periods=6).mean().to_numpy(),
                          "std_24h": y.rolling(24, min_periods=6).std().to_numpy(),
                          "recent_mean_7d": y.rolling(24 * 7, min_periods=24).mean().to_numpy()})
        f["segment_id"] = s
        f["_cutoff_s"] = unix_seconds(W.index) + 3600
        rows.append(f[f["y"].notna() & f["last_value"].notna()])
    X = pd.concat(rows, ignore_index=True)
    X["_target_s"] = X["_cutoff_s"] + (h - 1) * 3600
    tf = time_features(pd.DatetimeIndex(X["time"]), tz)
    for c in ("hour_sin", "hour_cos", "dow", "weekend", "rush", "rainy_season"):
        X[c] = tf[c].to_numpy()
    X["horizon_h"] = h
    X["hour_local"] = pd.DatetimeIndex(X["time"]).tz_convert(tz).hour
    return X


def _encode(X: pd.DataFrame, enc) -> pd.DataFrame:
    X = X.copy()
    X["seg_te"] = X["segment_id"].map(enc.seg).fillna(enc.global_mean).to_numpy(float)
    X["seghour_te"] = [enc.seghour.get((s, h), t) for s, h, t in zip(X["segment_id"], X["hour_local"], X["seg_te"])]
    X["recent_mean_7d"] = X["recent_mean_7d"].fillna(X["seghour_te"])
    return X


class _Impute:
    def __init__(self, X):
        self.med = X[FEATURES].median(numeric_only=True).fillna(0).to_dict()

    def __call__(self, X):
        M = X[FEATURES].copy()
        for c in ("lag_1h", "lag_2h", "same_hour_yesterday", "mean_3h", "mean_24h"):
            M[c] = M[c].fillna(M["seghour_te"])
        M = M.fillna(self.med)
        for c in LOG_FEATURES:
            M[c] = np.log1p(M[c].clip(lower=0))
        return M.to_numpy(float)


def _grids(cfg) -> dict:
    return {"SARIMAX": cfg.sarimax_grid, "XGBoost": cfg.xgb_grid, "SVR": cfg.svr_grid,
            "BSTS": cfg.bsts_grid, "GPR": [{}]}


def forecast(rema: pd.DataFrame, cfg, horizons=None, log=print) -> dict:
    """Train, select and test the thesis models on the stations' hourly PM2.5.

    Returns {"results": [one dict per horizon, like train.run_horizon], "splits": table,
    "series": the hourly station table}."""
    tz = cfg.timezone
    W = rema.pivot_table(index="time", columns="station", values="pm25")
    W = W.reindex(pd.date_range(W.index.min(), W.index.max(), freq="h", tz="UTC"))
    P = W.stack().rename("pm25").reset_index()
    P.columns = ["time", "segment_id", "pm25"]
    P = P.dropna(subset=["pm25"]).reset_index(drop=True)
    P["split"] = _splits(pd.DatetimeIndex(P["time"]), cfg)
    sp = P.groupby("split")["time"].agg(["min", "max", "size"]).reindex(["train", "val", "test"])
    sp = pd.DataFrame({"from": sp["min"].dt.tz_convert(tz).dt.strftime("%Y-%m-%d"),
                       "to": sp["max"].dt.tz_convert(tz).dt.strftime("%Y-%m-%d"), "station_hours": sp["size"]})
    ts_cache, results = {}, []

    def fit_ts(name, params, fit_splits, enc):
        key = (name, json.dumps(params, sort_keys=True), fit_splits)
        if key not in ts_cache:
            ts_cache[key] = make_ts(name, params, tz, cfg.ts_maxiter).fit(P[P["split"].isin(fit_splits)], enc)
        return ts_cache[key].bind(P, enc)

    def fit(name, params, Xf, Mf, Xe, Me, fit_splits, enc, n_trees=None, early=False):
        if name in TS_MODELS:
            return fit_ts(name, params, fit_splits, enc)
        yf, base = Xf["y"].to_numpy(float), level(Xf)
        if name == "XGBoost":
            if early:
                m = make_xgb(params, cfg.seed, cfg.xgb_max_trees, early_stop=100)
                return m.fit(Mf, yf, base, eval_set=[(Me, Xe["y"].to_numpy(float), level(Xe))], verbose=False)
            return make_xgb(params, cfg.seed, n_trees).fit(Mf, yf, base, verbose=False)
        if name == "SVR":
            return make_svr(params, cfg.svr_max_train).fit(Mf, yf, base)
        return make_gpr(Mf.shape[1], cfg.seed, max_rows=cfg.gpr_max_train).fit(Mf, yf, base)

    def stage(X, fit_splits, eval_split):
        enc = _encodings(P[P["split"].isin(fit_splits)], tz)
        X = _encode(X, enc)
        Xf, Xe = X[X["split"].isin(fit_splits)], X[X["split"] == eval_split]
        imp = _Impute(Xf)
        return enc, Xf, imp(Xf), Xe, imp(Xe)

    def rows(split, h, name, Xe, p, lo, hi):
        return pd.DataFrame({"split": split, "horizon_h": h, "model": name, "time": Xe["time"].to_numpy(),
                             "station": Xe["segment_id"].to_numpy(), "y": Xe["y"].to_numpy(), "pred": p,
                             "lo": np.nan if lo is None else lo, "hi": np.nan if hi is None else hi})

    from .train import select
    for h in (horizons or cfg.horizons_h):
        t0 = time.time()
        X = _examples(W, h, tz)
        X["split"] = _splits(pd.DatetimeIndex(X["time"]), cfg)
        out = {"horizon_h": h, "params": {}, "val": {}, "test": {}, "interval_q": {}, "aqi": {}, "tuning": []}
        preds, base = [], Baseline()

        enc, Xf, Mf, Xe, Me = stage(X, ("train",), "val")
        ye = Xe["y"].to_numpy(float)
        out["n_train"], out["n_val"] = len(Xf), len(Xe)
        p, _, _ = base.predict(Xe)
        out["val"][BASELINE] = regression_metrics(ye, p)
        preds.append(rows("val", h, BASELINE, Xe, p, None, None))
        for name, grid in _grids(cfg).items():
            best = None
            for params in grid:
                m = fit(name, params, Xf, Mf, Xe, Me, ("train",), enc, early=True)
                p, lo, hi = m.predict(Xe, Me)
                sc = regression_metrics(ye, p)
                out["tuning"].append({"horizon_h": h, "model": name, "params": json.dumps(params, sort_keys=True),
                                      "val_RMSE": sc["RMSE"], "val_MAE": sc["MAE"], "val_sMAPE": sc["sMAPE"],
                                      "AIC": getattr(m, "aic", None), "BIC": getattr(m, "bic", None),
                                      "best_iteration": int(m.est.best_iteration) + 1 if name == "XGBoost" else None})
                if best is None or sc["RMSE"] < best[0]:
                    best = (sc["RMSE"], params, m)
            _, params, m = best
            if name in TS_MODELS:
                m.bind(P, enc)
            m.calibrate_interval(Xe, Me, ye, cfg.pi_level)
            if name == "XGBoost":
                params = {**params, "n_trees": int(m.est.best_iteration) + 1}
            out["params"][name], out["interval_q"][name] = params, m.interval_q
            p, lo, hi = m.predict(Xe, Me)
            out["val"][name] = regression_metrics(ye, p, lo, hi)
            preds.append(rows("val", h, name, Xe, p, lo, hi))
        out["chosen"], out["chosen_beats_persistence"] = select(out["val"])

        enc, Xf, Mf, Xe, Me = stage(X, ("train", "val"), "test")
        ye = Xe["y"].to_numpy(float)
        out["n_test"] = len(Xe)
        p, _, _ = base.predict(Xe)
        out["test"][BASELINE], out["aqi"][BASELINE] = regression_metrics(ye, p), aqi_report(ye, p)
        preds.append(rows("test", h, BASELINE, Xe, p, None, None))
        for name in MODELS:
            params = dict(out["params"][name])
            n_trees = params.pop("n_trees", None)
            m = fit(name, params, Xf, Mf, Xe, Me, ("train", "val"), enc, n_trees=n_trees)
            m.pi_level = cfg.pi_level
            if name not in TS_MODELS:
                m.interval_q = out["interval_q"][name]
            p, lo, hi = m.predict(Xe, Me)
            out["test"][name], out["aqi"][name] = regression_metrics(ye, p, lo, hi), aqi_report(ye, p)
            preds.append(rows("test", h, name, Xe, p, lo, hi))
            if name == "XGBoost":
                out["xgb_importance"] = (pd.Series(m.est.feature_importances_, index=FEATURES)
                                         .sort_values(ascending=False).round(4).to_dict())
        out["predictions"] = pd.concat(preds, ignore_index=True)
        log(f"  REMA h={h:>2}: test RMSE " + ", ".join(f"{n} {out['test'][n]['RMSE']:.2f}" for n in out["test"])
            + f" -> chosen {out['chosen']}  ({time.time() - t0:.0f} s)")
        results.append(out)
    return {"results": results, "splits": sp, "series": W}


def compare_with_device(device_metrics: pd.DataFrame, rema_metrics: pd.DataFrame,
                        cols=("RMSE", "MAE", "sMAPE", "R2", "skill_vs_persistence")) -> pd.DataFrame:
    """Test metrics of each model on the device's passes and on the REMA stations, side by side."""
    key = ["horizon_h", "model"]
    a = device_metrics[device_metrics["split"] == "test"].set_index(key)[list(cols)]
    b = rema_metrics[rema_metrics["split"] == "test"].set_index(key)[list(cols)]
    out = a.join(b, lsuffix="_device", rsuffix="_REMA", how="outer")
    return out[[f"{c}_{s}" for c in cols for s in ("device", "REMA")]].sort_index().round(3)
