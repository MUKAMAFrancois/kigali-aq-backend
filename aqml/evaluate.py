"""Metrics, reported per horizon, as the thesis defines them (Ch. 3):

  regression   RMSE, MAE, MAPE, sMAPE, MBE (mean bias error = mean of predicted - observed), R2
  intervals    coverage and mean width of the 95% prediction interval
  alerts       AQI category accuracy and macro-F1; per class precision / recall / F1 and the
               confusion matrix; and the alert itself (PM2.5 at or above the "Unhealthy for
               sensitive groups" threshold): precision, recall, F1 (aqi_report)
  skill        1 - RMSE / RMSE(persistence), per split and horizon

plus breakdowns by corridor and by input age.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

# US EPA PM2.5 categories (2024 revision), ug/m3 upper bounds
AQI_EDGES = [-np.inf, 9.0, 35.4, 55.4, 125.4, 225.4, np.inf]
AQI_LABELS = ["Good", "Moderate", "Unhealthy for sensitive groups", "Unhealthy", "Very unhealthy", "Hazardous"]
AGE_BINS = [-np.inf, 60, 6 * 60, 24 * 60, np.inf]
AGE_LABELS = ["< 1 h", "1-6 h", "6-24 h", "> 24 h"]
BASELINE = "Persistence"
ALERT_PM25 = 35.5            # an alert is issued from "Unhealthy for sensitive groups" upwards


def aqi_category(pm) -> np.ndarray:
    pm = np.floor(np.asarray(pm, float) * 10) / 10            # EPA truncation to 0.1
    return pd.cut(pm, AQI_EDGES, labels=AQI_LABELS).astype(str)


def regression_metrics(y, p, lo=None, hi=None) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    pos = y > 0                                     # MAPE is undefined at a zero observation
    denom = np.abs(y) + np.abs(p)
    out = {"n": int(len(y)),
           "RMSE": float(np.sqrt(np.mean(e ** 2))),
           "MAE": float(np.mean(np.abs(e))),
           "MAPE": float(100 * np.mean(np.abs(e[pos]) / y[pos])) if pos.any() else np.nan,
           "sMAPE": float(100 * np.mean(np.where(denom > 0, 2 * np.abs(e) / np.where(denom > 0, denom, 1), 0))),
           "MBE": float(np.mean(e)),
           "R2": float(1 - np.sum(e ** 2) / ss_tot) if ss_tot > 0 else np.nan}
    out["bias"] = out["MBE"]                        # older name, still read by the API and dashboard
    ya, pa = aqi_category(y), aqi_category(p)
    present = sorted(set(ya))
    out["AQI_accuracy"] = float(np.mean(ya == pa))
    out["AQI_macro_F1"] = float(f1_score(ya, pa, labels=present, average="macro", zero_division=0))
    if lo is not None and hi is not None:
        out["PI_coverage"] = float(np.mean((y >= lo) & (y <= hi)))
        out["PI_width"] = float(np.mean(hi - lo))
    return out


def alert_metrics(y, p, threshold: float = ALERT_PM25) -> dict:
    """The alert as a yes/no decision: is PM2.5 at or above `threshold`? Precision is the share
    of issued alerts that were right, recall the share of real episodes that were alerted."""
    yt = np.floor(np.asarray(y, float) * 10) / 10 >= threshold
    yp = np.floor(np.asarray(p, float) * 10) / 10 >= threshold
    tp, fp, fn = int(np.sum(yt & yp)), int(np.sum(~yt & yp)), int(np.sum(yt & ~yp))
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if tp else (0.0 if tp + fp + fn else np.nan)
    return {"threshold": threshold, "events": int(yt.sum()), "alerts": int(yp.sum()),
            "TP": tp, "FP": fp, "FN": fn, "TN": int(np.sum(~yt & ~yp)),
            "precision": float(prec), "recall": float(rec), "F1": float(f1),
            "accuracy": float(np.mean(yt == yp)) if len(yt) else np.nan}


def aqi_report(y, p) -> dict:
    """Alert quality: confusion matrix over the AQI classes that occur, and precision, recall
    and F1 per class. Rows of the matrix are observed classes, columns predicted."""
    ya, pa = aqi_category(y), aqi_category(p)
    labels = [c for c in AQI_LABELS if c in set(ya) | set(pa)]
    prec, rec, f1, sup = precision_recall_fscore_support(ya, pa, labels=labels, zero_division=0)
    return {"labels": labels,
            "confusion": confusion_matrix(ya, pa, labels=labels).tolist(),
            "per_class": {c: {"precision": float(prec[i]), "recall": float(rec[i]), "F1": float(f1[i]),
                              "support": int(sup[i])} for i, c in enumerate(labels)},
            "macro_F1": float(np.mean([f1[i] for i, c in enumerate(labels) if sup[i] > 0])) if sup.sum() else np.nan,
            "accuracy": float(np.mean(ya == pa)),
            "alert": alert_metrics(y, p)}


def add_skill(table: pd.DataFrame) -> pd.DataFrame:
    """Skill = 1 - RMSE / RMSE(persistence), per split and horizon (positive = better)."""
    t = table.copy()
    ref = t[t["model"] == BASELINE].set_index(["split", "horizon_h"])["RMSE"]
    key = list(zip(t["split"], t["horizon_h"]))
    t["skill_vs_persistence"] = 1 - t["RMSE"].to_numpy() / ref.reindex(key).to_numpy()
    return t


def beats_baseline(m: dict, base: dict) -> bool:
    """The thesis's first selection test: better than persistence on both RMSE and MAE."""
    return m["RMSE"] < base["RMSE"] and m["MAE"] < base["MAE"]


def breakdown(pred: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for (m, h, g), d in pred.groupby(["model", "horizon_h", by], observed=True):
        r = regression_metrics(d["y"], d["pred"])
        rows.append({"model": m, "horizon_h": h, by: g, "n": r["n"], "MAE": r["MAE"], "RMSE": r["RMSE"], "MBE": r["MBE"]})
    return pd.DataFrame(rows)


def age_bucket(age_min) -> pd.Categorical:
    return pd.cut(np.asarray(age_min, float), AGE_BINS, labels=AGE_LABELS)
