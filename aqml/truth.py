"""Synthetic data only: does the pipeline recover what the generator hid?

1. Segment effects: within each session, how much higher or lower each road segment reads than
   the session average, compared with the generator's hidden segment offsets.
2. Sensor vs true air: measured PM2.5 against the true value before the sensor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import quantise


def segment_recovery(passes: pd.DataFrame, truth_segments: pd.DataFrame, min_passes: int = 5) -> tuple[pd.DataFrame, dict]:
    p = passes.copy()
    p["lr"] = np.log(p["pm25"].clip(lower=0.1))
    # Centre on the *run* (a stretch broken only by 30-min idles), not the 90 s session.
    # A session can be two minutes long, and centring inside one of those would remove the
    # between-segment signal this function exists to recover.
    p["resid"] = p["lr"] - p.groupby("run_id")["lr"].transform("mean")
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
    key = ["device_id", "datetime"]
    t = truth.copy()
    t["datetime"] = quantise(pd.to_datetime(t["datetime"], utc=True, format="mixed"))
    t["device_id"] = t["device_id"].astype("string")
    valid = readings[readings["pm_valid"]]
    m = valid.merge(t[key + ["pm25_true"]], on=key)
    # If the two sides ever quantise differently this merge returns nothing and the
    # recovery metrics go quietly empty, so fail loudly instead.
    if len(m) < 0.5 * len(valid):
        raise ValueError(f"ground-truth join matched only {len(m)} of {len(valid)} valid readings; "
                         f"check that both sides use the same 30 s grid and device_id")
    ratio = m["pm25"] / m["pm25_true"]
    e = m["pm25"] - m["pm25_true"]
    return {"n": int(len(m)), "median_ratio_measured_to_true": float(ratio.median()),
            "MAE": float(e.abs().mean()), "bias": float(e.mean()),
            "R2": float(1 - (e ** 2).sum() / ((m["pm25_true"] - m["pm25_true"].mean()) ** 2).sum())}
