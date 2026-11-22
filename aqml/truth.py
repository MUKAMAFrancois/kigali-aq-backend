"""Synthetic data only: does the pipeline recover what the generator hid?

1. Segment effects: within each session, how much higher or lower each road segment reads than
   the session average, compared with the generator's hidden segment offsets.
2. Sensor vs true air: measured PM2.5 against the true value before the sensor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def segment_recovery(passes: pd.DataFrame, truth_segments: pd.DataFrame, min_passes: int = 5) -> tuple[pd.DataFrame, dict]:
    p = passes.copy()
    p["lr"] = np.log(p["pm25"].clip(lower=0.1))
    p["resid"] = p["lr"] - p.groupby("boot_id")["lr"].transform("mean")    # relative to the session
    est = p.groupby(["corridor_id", "segment_id"])["resid"].agg(["mean", "size"]).reset_index()
    est = est[est["size"] >= min_passes]
    t = truth_segments[["segment_id", "log_offset"]]
    m = est.merge(t, on="segment_id")
    # compare within corridors: centre both on each corridor's average
    m["est"] = m["mean"] - m.groupby("corridor_id")["mean"].transform("mean")
    m["true"] = m["log_offset"] - m.groupby("corridor_id")["log_offset"].transform("mean")
    summary = {
        "segments_compared": int(len(m)),
        "pearson_r": float(np.corrcoef(m["est"], m["true"])[0, 1]),
        "spearman_r": float(m[["est", "true"]].corr(method="spearman").iloc[0, 1]),
        "mean_abs_error_pct": float(100 * np.mean(np.abs(np.exp(m["est"] - m["true"]) - 1))),
    }
    return m, summary


def sensor_vs_truth(readings: pd.DataFrame, truth: pd.DataFrame) -> dict:
    m = readings[readings["pm_valid"]].merge(truth[["boot_id", "seq", "pm25_true"]], on=["boot_id", "seq"])
    ratio = m["pm25"] / m["pm25_true"]
    e = m["pm25"] - m["pm25_true"]
    return {"n": int(len(m)), "median_ratio_measured_to_true": float(ratio.median()),
            "MAE": float(e.abs().mean()), "bias": float(e.mean()),
            "R2": float(1 - (e ** 2).sum() / ((m["pm25_true"] - m["pm25_true"].mean()) ** 2).sum())}
