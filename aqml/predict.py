"""Live forecasting with exported artifacts (used by the API and the live demo).

    from aqml.predict import Forecaster
    fc = Forecaster.load("artifacts")
    table = fc.forecast(readings_df, lat=-1.95, lon=30.06)   # readings in air_quality_readings format

Forecasts for any coordinates (nearest road segment is used for place features); without
lat/lon, the device's latest valid GPS position is used. Forecasts whose target time falls
outside the hours the device measures (model card: observed_hours_local) are flagged with
in_observed_hours = False, because the models have never seen those hours.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import Config
from .data import load_segments
from .evaluate import aqi_category
from .features import Context, build_features, build_passes
from .geo import SegmentIndex, snap_readings
from .qc import run_qc


def ready(model, ctx: Context, encodings):
    """A time-series model forecasts from a series, not from the feature row: run its Kalman
    filter over the passes in this context first. Feature-table models need nothing.

    A shallow copy is bound, never the loaded model itself: the API answers requests on a
    thread pool, and two requests binding one shared object would forecast from each other's
    series."""
    if getattr(model, "kind", None) == "ts":
        return copy.copy(model).bind(ctx.passes, encodings)
    return model


def load_bundle(models_dir: Path, h) -> dict:
    """Load one horizon's model (see aqml.export.save_bundle)."""
    bundle = joblib.load(Path(models_dir) / f"model_h{h}.joblib")
    if bundle.get("xgb_file"):
        import xgboost as xgb
        est = xgb.XGBRegressor()
        est.load_model(Path(models_dir) / bundle["xgb_file"])
        bundle["model"].est = est
    return bundle


class Forecaster:
    def __init__(self, models: dict, encodings: dict, index: SegmentIndex, card: dict, cfg: Config):
        self.models, self.encodings, self.index, self.card, self.cfg = models, encodings, index, card, cfg

    @classmethod
    def load(cls, artifact_dir) -> "Forecaster":
        d = Path(artifact_dir)
        card = json.loads((d / "model_card.json").read_text())
        models = {int(h): load_bundle(d / "models", h) for h in card["horizons_h"]}
        enc = json.loads((d / "encodings.json").read_text())
        index = SegmentIndex(load_segments(d / "segments.csv"))
        return cls(models, enc, index, card, Config(data_dir=d, out_dir=d))

    @property
    def horizons(self) -> list[int]:
        return sorted(self.models)

    def forecast(self, readings: pd.DataFrame, lat: float | None = None, lon: float | None = None,
                 now: pd.Timestamp | None = None, horizons=None) -> pd.DataFrame:
        df, _ = run_qc(readings, self.cfg, bbox=self.index.bbox(self.cfg.gps_bbox_margin_deg))
        now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
        df = df[df["event_time"] <= now]
        df = snap_readings(df, self.index, self.cfg.snap_max_m)
        if lat is None or lon is None:
            g = df[df["gps_valid"]]
            if g.empty:
                raise ValueError("no valid GPS position in the readings; pass lat and lon")
            lat, lon = float(g["latitude"].iloc[-1]), float(g["longitude"].iloc[-1])
        ctx = Context(df, build_passes(df, self.cfg.timezone, self.cfg.gap_break_s))
        h0, h1 = self.card.get("observed_hours_local", [8, 21])
        rows = []
        for h in (horizons or self.horizons):
            bundle = self.models[int(h)]
            target = now + pd.Timedelta(hours=int(h))
            X = build_features(ctx, self.encodings, self.index, target_utc=[target], cutoff_utc=[now],
                               lat=[lat], lon=[lon], tz=self.cfg.timezone)
            M = bundle["imputer"].transform(X, bundle["columns"])
            p, lo, hi = ready(bundle["model"], ctx, self.encodings).predict(X, M)
            hour = target.tz_convert(self.cfg.timezone)
            hour = hour.hour + hour.minute / 60
            inside = bool(h0 <= hour < h1)
            rows.append({
                "horizon_h": int(h), "generated_at": now, "target_time": target,
                # False = no measurements were ever collected at this time of day: extrapolation
                "in_observed_hours": inside,
                "note": "" if inside else (f"Target time is outside the hours the device measures "
                                           f"({h0:02d}:00-{h1:02d}:00); low confidence."),
                "lat": lat, "lon": lon, "segment_id": X.attrs["segment_id"][0],
                "corridor_id": X.attrs["corridor_id"][0], "dist_to_segment_m": float(X["dist_to_segment_m"].iloc[0]),
                "predicted_pm25": float(p[0]),
                "lower": float(lo[0]) if lo is not None else np.nan,
                "upper": float(hi[0]) if hi is not None else np.nan,
                "aqi_category": aqi_category(p)[0],
                "input_age_min": float(X["last_age_min"].iloc[0]) if pd.notna(X["last_age_min"].iloc[0]) else None,
                "model": bundle["model"].name, "model_version": self.card["model_version"],
            })
        return pd.DataFrame(rows)


    def forecast_segments(self, readings: pd.DataFrame, horizon: int, now=None) -> pd.DataFrame:
        """Forecast for every road segment (for the map), using the device's recent readings."""
        df, _ = run_qc(readings, self.cfg, bbox=self.index.bbox(self.cfg.gps_bbox_margin_deg))
        now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
        df = df[df["event_time"] <= now]
        df = snap_readings(df, self.index, self.cfg.snap_max_m)
        ctx = Context(df, build_passes(df, self.cfg.timezone, self.cfg.gap_break_s))
        seg = self.index.seg
        target = now + pd.Timedelta(hours=int(horizon))
        X = build_features(ctx, self.encodings, self.index, target_utc=[target] * len(seg), cutoff_utc=[now] * len(seg),
                           segment_ids=seg["segment_id"].to_numpy(), tz=self.cfg.timezone)
        b = self.models[int(horizon)]
        p, lo, hi = ready(b["model"], ctx, self.encodings).predict(X, b["imputer"].transform(X, b["columns"]))
        return pd.DataFrame({"segment_id": seg["segment_id"].to_numpy(), "predicted_pm25": p,
                             "lower": lo if lo is not None else np.nan, "upper": hi if hi is not None else np.nan})

    def in_observed_hours(self, target) -> bool:
        h0, h1 = self.card.get("observed_hours_local", [8, 21])
        t = pd.Timestamp(target).tz_convert(self.cfg.timezone)
        return bool(h0 <= t.hour + t.minute / 60 < h1)
