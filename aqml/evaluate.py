"""Metrics, reported per horizon: MAE, RMSE, R2, bias, skill vs baselines, interval coverage,
AQI category accuracy, and breakdowns by corridor and by input age."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

# US EPA PM2.5 categories (2024 revision), ug/m3 upper bounds
AQI_EDGES = [-np.inf, 9.0, 35.4, 55.4, 125.4, 225.4, np.inf]
AQI_LABELS = ["Good", "Moderate", "Unhealthy for sensitive groups", "Unhealthy", "Very unhealthy", "Hazardous"]
AGE_BINS = [-np.inf, 60, 6 * 60, 24 * 60, np.inf]
AGE_LABELS = ["< 1 h", "1-6 h", "6-24 h", "> 24 h"]


def aqi_category(pm) -> np.ndarray:
    pm = np.floor(np.asarray(pm, float) * 10) / 10            # EPA truncation to 0.1
    return pd.cut(pm, AQI_EDGES, labels=AQI_LABELS).astype(str)


def regression_metrics(y, p, lo=None, hi=None) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    out = {"n": int(len(y)), "MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
           "R2": float(1 - np.sum(e ** 2) / ss_tot) if ss_tot > 0 else np.nan, "bias": float(np.mean(e))}
    ya, pa = aqi_category(y), aqi_category(p)
    present = sorted(set(ya))
    out["AQI_accuracy"] = float(np.mean(ya == pa))
    out["AQI_macro_F1"] = float(f1_score(ya, pa, labels=present, average="macro", zero_division=0))
    if lo is not None and hi is not None:
        out["PI90_coverage"] = float(np.mean((y >= lo) & (y <= hi)))
        out["PI90_width"] = float(np.mean(hi - lo))
    return out


def add_skill(table: pd.DataFrame) -> pd.DataFrame:
    """Skill = 1 - RMSE / RMSE(baseline), per split and horizon (positive = better)."""
    t = table.copy()
    for base, col in (("Persistence", "skill_vs_persistence"), ("Segment-hour average", "skill_vs_segment_hour")):
        ref = t[t["model"] == base].set_index(["split", "horizon_h"])["RMSE"]
        key = list(zip(t["split"], t["horizon_h"]))
        t[col] = 1 - t["RMSE"].to_numpy() / ref.reindex(key).to_numpy()
    return t


def breakdown(pred: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for (m, h, g), d in pred.groupby(["model", "horizon_h", by], observed=True):
        r = regression_metrics(d["y"], d["pred"])
        rows.append({"model": m, "horizon_h": h, by: g, "n": r["n"], "MAE": r["MAE"], "RMSE": r["RMSE"], "bias": r["bias"]})
    return pd.DataFrame(rows)


def age_bucket(age_min) -> pd.Categorical:
    return pd.cut(np.asarray(age_min, float), AGE_BINS, labels=AGE_LABELS)
