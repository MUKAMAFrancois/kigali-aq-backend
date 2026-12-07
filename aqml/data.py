"""Load the readings table (synthetic CSV or a Supabase export) and road segments."""
from __future__ import annotations

import numpy as np
import pandas as pd

# The air_quality_readings table: exactly the variables defined in the research
# proposal. Anything derived from them -- AQI, road segment, lags, rolling means --
# is computed in the pipeline and deliberately not stored.
READING_COLUMNS = ["device_id", "datetime", "corridor", "latitude", "longitude",
                   "pm25", "pm10", "so2", "co2", "co", "no2",
                   "temperature", "humidity", "pressure"]

# Columns a frame may carry that the pipeline does not require. position_source is not
# in the table: the API derives it in memory (measured fix vs filled-in station
# position) before QC. Preserved when present and never invented when absent.
OPTIONAL_COLUMNS = ["position_source"]

NUMERIC_COLUMNS = ["latitude", "longitude", "pm25", "pm10", "so2", "co2", "co", "no2",
                   "temperature", "humidity", "pressure"]

GRID_S = 30                     # the device samples every 30 s
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def epoch_seconds(ts) -> pd.Series:
    """Seconds since the epoch, as floats. Unit-safe: dividing by a Timedelta works
    whether pandas stored the timestamps as nanoseconds, microseconds or seconds,
    which astype('int64') does not. NaT becomes NaN."""
    return (pd.to_datetime(pd.Series(ts), utc=True) - EPOCH) / pd.Timedelta(seconds=1)


def quantise(ts, grid_s: int = GRID_S) -> pd.Series:
    """Snap timestamps to the 30 s sampling grid.

    The device aims for one sample every 30 s but its clock jitters and a GPS
    re-sync can step it. Without snapping no two timestamps would ever match, so
    (device_id, datetime) would not reject a duplicate and "how many readings are
    missing?" would have no denominator.

    floor(x / 30 + 0.5) * 30 -- round half up. The same rounding runs in
    generator/grid.py and in snap_datetime_to_grid() in supabase/schema.sql, and
    all three must agree. Note that Series.dt.round() rounds half to *even*, which
    disagrees on exact ties, so it is deliberately not used.
    """
    snapped = np.floor(epoch_seconds(ts) / grid_s + 0.5) * grid_s
    return pd.to_datetime(snapped, unit="s", utc=True)


def prepare_readings(df: pd.DataFrame, *, strict: bool = False) -> pd.DataFrame:
    """Coerce a readings frame to the table's contract: UTC timestamps on the 30 s
    grid, numeric measurements, and an `event_time` alias for the pipeline.

    `event_time` is the pipeline's name for "when the measurement happened". It is
    assigned here rather than in run_qc so that callers which consume the store
    directly (the API, the live forecaster) get it without going through QC.
    """
    missing = [c for c in READING_COLUMNS if c not in df.columns]
    if missing:
        if strict:
            raise ValueError(f"readings are missing required columns: {missing}")
        for c in missing:
            df[c] = np.nan
    df = df.copy()
    df["datetime"] = quantise(pd.to_datetime(df["datetime"], utc=True, format="mixed", errors="coerce"))
    for c in NUMERIC_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("device_id", "corridor"):
        df[c] = df[c].astype("string")
    for c in OPTIONAL_COLUMNS:
        if c in df.columns:
            df[c] = df[c].astype("string")
    df["event_time"] = df["datetime"]
    return df


def load_readings(path, *, strict: bool = True) -> pd.DataFrame:
    """air_quality_readings export. Timestamps become timezone-aware UTC on the 30 s grid."""
    return prepare_readings(pd.read_csv(path), strict=strict)


def load_segments(path) -> pd.DataFrame:
    seg = pd.read_csv(path, keep_default_na=False)
    for c in ("seq", "start_m", "end_m", "length_m", "mid_lat", "mid_lon"):
        seg[c] = pd.to_numeric(seg[c])
    n = seg.groupby("corridor_id")["seq"].transform("max").clip(lower=1)
    seg["seg_pos"] = seg["seq"] / n                      # 0 = corridor start, 1 = corridor end
    return seg.reset_index(drop=True)
