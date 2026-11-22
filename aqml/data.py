"""Load the readings table (synthetic CSV or a Supabase export) and road segments."""
from __future__ import annotations

import pandas as pd

BOOL_COLS = ["gps_fix", "pms_ok", "bme_ok", "gas_warm"]


def _to_bool(s: pd.Series) -> pd.Series:
    return s.map(lambda v: str(v).strip().lower() in ("true", "1", "t")).astype(bool)


def load_readings(path) -> pd.DataFrame:
    """sensor_readings_v2 export. Timestamps become timezone-aware UTC; flags become booleans."""
    df = pd.read_csv(path)
    for c in ("received_at", "sampled_at"):
        df[c] = pd.to_datetime(df[c], utc=True, format="mixed", errors="coerce")
    for c in BOOL_COLS:
        if c in df:
            df[c] = _to_bool(df[c])
    return df


def load_segments(path) -> pd.DataFrame:
    seg = pd.read_csv(path, keep_default_na=False)
    for c in ("seq", "start_m", "end_m", "length_m", "mid_lat", "mid_lon"):
        seg[c] = pd.to_numeric(seg[c])
    n = seg.groupby("corridor_id")["seq"].transform("max").clip(lower=1)
    seg["seg_pos"] = seg["seq"] / n                      # 0 = corridor start, 1 = corridor end
    return seg.reset_index(drop=True)
