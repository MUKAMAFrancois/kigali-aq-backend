"""Calibration of the PM2.5 sensor against a reference station (thesis Section 3.7).

Inputs
  * the device's readings while it stood next to the reference station: ordinary rows of
    air_quality_readings.csv (same device_id, any position);
  * reference.csv from the station: `datetime` (UTC, or local with --tz given) and `pm25`,
    optionally `pm10`, and optionally `check`: a label for each co-location period
    ("initial", "check 1", ...). Without it, periods are found from gaps of more than 2 days.

Steps
  colocate()    hourly means of the device (PM2.5, PM10, temperature, humidity) joined to the
                reference hours; hours with fewer than `min_readings` device readings are dropped
  calibrate()   the first co-location period, split chronologically (70 / 30): models fitted
                on the first part and scored on the second against the raw sensor:
                  Raw     sensor as it is
                  Linear  ref = a + b * sensor
                  MLR     ref = a + b * sensor + c * temperature + d * humidity
                  RF      random forest on sensor, temperature, humidity
                Acceptable (thesis): lower MAE and RMSE than raw, |MBE| closer to 0, R2 not lower.
  drift()       every later period scored with the model from the first one; recalibration is
                due when MAE rises more than `mae_rise` over the initial validation MAE or
                |MBE| exceeds `max_bias`.
  apply()       calibrated PM2.5 for any readings (keeps the raw value in pm25_raw).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

FEATURES = {"Linear": ["sensor_pm25"], "MLR": ["sensor_pm25", "temperature", "humidity"],
            "RF": ["sensor_pm25", "temperature", "humidity"]}


def load_reference(path, tz: str | None = None) -> pd.DataFrame:
    ref = pd.read_csv(path)
    t = pd.to_datetime(ref["datetime"])
    ref["datetime"] = (t.dt.tz_localize(tz).dt.tz_convert("UTC") if tz and t.dt.tz is None
                       else (t.dt.tz_localize("UTC") if t.dt.tz is None else t.dt.tz_convert("UTC")))
    return ref


def colocate(readings: pd.DataFrame, reference: pd.DataFrame, device_id: str | None = None,
             freq: str = "1h", min_readings: int = 30) -> pd.DataFrame:
    d = readings.copy()
    if device_id is not None:
        d = d[d["device_id"] == device_id]
    d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
    d = d[(d["pm25"] > 0) & (d["pm25"] < 1000)]                     # the same PM plausibility as QC
    cols = [c for c in ("pm25", "pm10", "temperature", "humidity") if c in d.columns]
    g = d.set_index("datetime")[cols].resample(freq)
    dev = g.mean().join(g["pm25"].count().rename("n_readings"))
    dev = dev[dev["n_readings"] >= min_readings].rename(columns={"pm25": "sensor_pm25", "pm10": "sensor_pm10"})
    ref = reference.copy()
    ref["datetime"] = pd.to_datetime(ref["datetime"], utc=True).dt.floor(freq)
    keep = ["pm25"] + [c for c in ("pm10", "check") if c in ref.columns]
    ref = ref.groupby("datetime").agg({c: ("first" if c == "check" else "mean") for c in keep})
    ref = ref.rename(columns={"pm25": "ref_pm25", "pm10": "ref_pm10"})
    out = dev.join(ref, how="inner").dropna(subset=["sensor_pm25", "ref_pm25"])
    if "check" not in out.columns:                                    # periods from gaps of > 2 days
        new = out.index.to_series().diff() > pd.Timedelta(days=2)
        out["check"] = ["initial" if i == 0 else f"check {i}" for i in new.cumsum()]
    return out


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ss = float(np.sum((y - y.mean()) ** 2))
    return {"n": int(len(y)), "MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MBE": float(np.mean(e)), "R2": float(1 - np.sum(e ** 2) / ss) if ss > 0 else np.nan,
            "r": float(np.corrcoef(y, p)[0, 1]) if len(y) > 2 else np.nan}


@dataclass
class Calibration:
    name: str
    features: list
    model: object = None
    coef: dict = field(default_factory=dict)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.name == "Raw":
            return X["sensor_pm25"].to_numpy(float)
        F = X[self.features].astype(float)
        F = F.fillna(F.median())
        return np.clip(self.model.predict(F.to_numpy()), 0, None)


def _fit(name: str, train: pd.DataFrame, seed: int = 42) -> Calibration:
    if name == "Raw":
        return Calibration("Raw", ["sensor_pm25"])
    feats = [f for f in FEATURES[name] if f in train.columns and train[f].notna().any()]
    X, y = train[feats].astype(float), train["ref_pm25"].to_numpy(float)
    X = X.fillna(X.median()).to_numpy()
    if name == "RF":
        m = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=seed).fit(X, y)
        return Calibration(name, feats, m, {"importance": dict(zip(feats, np.round(m.feature_importances_, 3)))})
    m = LinearRegression().fit(X, y)
    return Calibration(name, feats, m, {"intercept": float(m.intercept_), **dict(zip(feats, map(float, m.coef_)))})


def calibrate(hourly: pd.DataFrame, frac: float = 0.70, models=("Raw", "Linear", "MLR", "RF")) -> dict:
    """Fit on the first `frac` of the initial period, score on the rest. Returns the scores, the
    fitted calibrations, the chosen one (lowest validation RMSE among the fitted models) and
    whether it meets the acceptance rule."""
    first = hourly[hourly["check"] == hourly["check"].iloc[0]].sort_index()
    cut = int(round(len(first) * frac))
    cal, val = first.iloc[:cut], first.iloc[cut:]
    if len(cal) < 10 or len(val) < 5:
        raise ValueError(f"too few co-located hours to calibrate ({len(first)}; need about 15 or more)")
    fitted = {n: _fit(n, cal) for n in models}
    rows = []
    for n, c in fitted.items():
        for split, d in (("calibration", cal), ("validation", val)):
            rows.append({"model": n, "set": split, **metrics(d["ref_pm25"], c.predict(d))})
    scores = pd.DataFrame(rows)
    v = scores[scores["set"] == "validation"].set_index("model")
    best = v.drop(index="Raw").sort_values("RMSE").index[0]
    raw, b = v.loc["Raw"], v.loc[best]
    ok = bool(b["MAE"] < raw["MAE"] and b["RMSE"] < raw["RMSE"] and abs(b["MBE"]) <= abs(raw["MBE"])
              and (np.isnan(raw["R2"]) or b["R2"] >= raw["R2"] - 1e-9))
    return {"scores": scores.round(3), "models": fitted, "chosen": best, "acceptable": ok,
            "periods": {"calibration": [str(cal.index.min()), str(cal.index.max())],
                        "validation": [str(val.index.min()), str(val.index.max())]},
            "train": cal, "val": val}


def drift(hourly: pd.DataFrame, result: dict, mae_rise: float = 0.20, max_bias: float = 5.0) -> pd.DataFrame:
    """Each co-location period scored raw and with the chosen calibration; `recalibrate` marks
    the periods that break the rule (MAE up more than `mae_rise`, or |MBE| above `max_bias`)."""
    c = result["models"][result["chosen"]]
    base = metrics(result["val"]["ref_pm25"], c.predict(result["val"]))["MAE"]
    rows = []
    for k, d in hourly.groupby("check", sort=False):
        raw, cal = metrics(d["ref_pm25"], d["sensor_pm25"]), metrics(d["ref_pm25"], c.predict(d))
        rows.append({"period": k, "from": d.index.min(), "to": d.index.max(), "hours": len(d),
                     "raw_MAE": raw["MAE"], "raw_MBE": raw["MBE"], "cal_MAE": cal["MAE"], "cal_RMSE": cal["RMSE"],
                     "cal_MBE": cal["MBE"], "cal_R2": cal["R2"],
                     "recalibrate": bool(cal["MAE"] > base * (1 + mae_rise) or abs(cal["MBE"]) > max_bias)})
    t = pd.DataFrame(rows)
    num = t.select_dtypes("number").columns
    t[num] = t[num].round(3)
    return t


def apply(readings: pd.DataFrame, c: Calibration) -> pd.DataFrame:
    d = readings.copy()
    X = d.rename(columns={"pm25": "sensor_pm25"})
    ok = d["pm25"].notna()
    d["pm25_raw"] = d["pm25"]
    d.loc[ok, "pm25"] = c.predict(X[ok])
    return d


def to_json(result: dict) -> str:
    c = result["models"][result["chosen"]]
    return json.dumps({"chosen": c.name, "features": c.features, "coef": c.coef,
                       "acceptable": result["acceptable"], "periods": result["periods"]}, indent=2, default=str)


def plot(result: dict, hourly: pd.DataFrame | None = None):
    """Validation hours: raw and calibrated sensor against the reference (1:1 line); and, with
    `hourly`, the bias of each co-location period."""
    import matplotlib.pyplot as plt
    val, c = result["val"], result["models"][result["chosen"]]
    n = 2 if hourly is not None and hourly["check"].nunique() > 1 else 1
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5))
    ax = np.atleast_1d(axes)[0]
    ax.scatter(val["ref_pm25"], val["sensor_pm25"], s=12, alpha=0.6, label="raw sensor", color="#9e9e9e")
    ax.scatter(val["ref_pm25"], c.predict(val), s=12, alpha=0.7, label=f"calibrated ({c.name})", color="#1565c0")
    lim = [0, float(np.nanmax([val["ref_pm25"].max(), val["sensor_pm25"].max()])) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("reference PM2.5 (ug/m3)"); ax.set_ylabel("sensor PM2.5 (ug/m3)")
    ax.set_title("Validation hours"); ax.legend()
    if n == 2:
        t = drift(hourly, result)
        ax2 = axes[1]
        ax2.plot(t["period"], t["raw_MBE"], "o-", color="#9e9e9e", label="raw")
        ax2.plot(t["period"], t["cal_MBE"], "o-", color="#1565c0", label="calibrated")
        ax2.axhline(0, color="k", lw=0.8)
        ax2.set_ylabel("mean bias (ug/m3)"); ax2.set_title("Bias at each co-location check"); ax2.legend()
    fig.tight_layout()
    return fig
