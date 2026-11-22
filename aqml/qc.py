"""Quality control: duplicates, missing timestamps, device flags, plausibility and GPS checks.

Nothing is deleted from the raw table; each reading gets validity flags, and a QC report
counts what was flagged and why.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config


def _haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6_371_008.8 * np.arcsin(np.sqrt(a))


def fill_event_time(df: pd.DataFrame) -> pd.Series:
    """Event time per reading. When sampled_at is missing (no GPS time yet), rebuild it from
    another reading of the same power-on: t = t_ref + (uptime - uptime_ref). If a power-on has
    no timestamp at all, fall back to received_at."""
    t = df["sampled_at"].copy()
    ref = df.dropna(subset=["sampled_at"]).groupby("boot_id").first()
    miss = t.isna()
    if miss.any():
        b = df.loc[miss, "boot_id"]
        has = b.isin(ref.index)
        idx = b[has].index
        t_ref = ref.loc[b[has], "sampled_at"].to_numpy()
        u_ref = ref.loc[b[has], "uptime_s"].to_numpy()
        t.loc[idx] = pd.to_datetime(t_ref, utc=True) + pd.to_timedelta(df.loc[idx, "uptime_s"].to_numpy() - u_ref, unit="s")
        rest = miss & ~df.index.isin(idx)
        t.loc[rest] = df.loc[rest, "received_at"]
    return t


def run_qc(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    rep = {"rows_in": int(len(df))}
    df = df.sort_values("received_at", kind="stable")
    dup = df.duplicated(["device_id", "boot_id", "seq"], keep="first")
    rep["duplicates_removed"] = int(dup.sum())
    df = df[~dup].copy()

    rep["timestamps_rebuilt"] = int(df["sampled_at"].isna().sum())
    df["event_time"] = fill_event_time(df)
    df = df.sort_values(["event_time", "boot_id", "seq"]).reset_index(drop=True)

    # PM validity: sensor ok, plausible, PM2.5 not above PM10
    pm_bad_flag = ~df["pms_ok"] | df["pm25"].isna()
    pm_implaus = (df["pm25"] <= 0) | (df["pm25"] > cfg.pm_max)
    pm_inverted = df["pm25"] > df["pm10"] * 1.05
    df["pm_valid"] = ~(pm_bad_flag | pm_implaus | pm_inverted)
    rep["pm_flagged"] = {"sensor_flag_or_missing": int(pm_bad_flag.sum()),
                         "implausible": int((pm_implaus & ~pm_bad_flag).sum()),
                         "pm25_above_pm10": int((pm_inverted & ~pm_bad_flag & ~pm_implaus).sum())}

    # GPS validity: fix, HDOP, no implausible jumps within a power-on
    gps = df["gps_fix"] & df["lat"].notna() & (df["hdop"].fillna(99) <= cfg.gps_max_hdop)
    jump = pd.Series(False, index=df.index)
    g = df[gps].sort_values(["boot_id", "event_time"])
    def kmh_to(k):        # implied speed to the neighbouring fix k steps away (same power-on only)
        same = g["boot_id"].eq(g["boot_id"].shift(k))
        dist = _haversine_m(g["lat"].shift(k), g["lon"].shift(k), g["lat"], g["lon"])
        dt = (g["event_time"] - g["event_time"].shift(k)).dt.total_seconds().abs()
        return (dist / dt.replace(0, np.nan) * 3.6).where(same)
    v_prev, v_next = kmh_to(1), kmh_to(-1)
    # a jump is too fast both arriving and leaving (a spike), or too fast arriving at the last fix
    spike = (v_prev > cfg.gps_max_kmh) & ((v_next > cfg.gps_max_kmh) | v_next.isna())
    jump.loc[g.index] = spike.fillna(False)
    df["gps_valid"] = gps & ~jump
    rep["gps_flagged"] = {"no_fix_or_poor_hdop": int((~gps).sum()), "jumps": int(jump.sum())}

    df["weather_valid"] = df["bme_ok"] & df["temp_c"].notna()
    rep["weather_flagged"] = int((~df["weather_valid"]).sum())
    rep["rows_out"] = int(len(df))
    rep["pm_valid_rows"] = int(df["pm_valid"].sum())
    rep["pm_and_gps_valid_rows"] = int((df["pm_valid"] & df["gps_valid"]).sum())
    return df, rep
