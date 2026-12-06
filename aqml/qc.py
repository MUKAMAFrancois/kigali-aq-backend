"""Quality control: identity, sessions, value plausibility and gap statistics.

The device reports measurements only -- there are no sensor flags, no device-status
columns and no upload metadata. Everything here is therefore inferred from the
values themselves and from the shape of the timestamp series:

  * a stalled PMS shows up as missing PM, or as the same value repeated;
  * a failed BME shows up as missing or out-of-range weather, and pressure is the
    sharpest test of the three (Kigali sits near 840 hPa, so a failed sensor
    reading 0 or a sea-level 1013 is unmistakable);
  * a lost GPS fix shows up as a missing or frozen position;
  * lost connectivity shows up as a hole in the 30 s series.

Nothing is deleted from the raw table: each reading gets validity flags, and the QC
report counts what was flagged and why. The report is published in
model_card.json["qc"] and drives the dashboard's system-health page, so its
thresholds travel with it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .data import GRID_S, epoch_seconds

# Fallback bounding box for Kigali, used when no segment geometry is available.
# The real box is derived from segments.csv, so it follows the corridors.
KIGALI_BBOX = (-2.10, -1.80, 29.95, 30.25)      # lat_min, lat_max, lon_min, lon_max


def _haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6_371_008.8 * np.arcsin(np.sqrt(a))


def sessionise(df: pd.DataFrame, gap_s: float, prefix: str) -> pd.Series:
    """Label maximal stretches of readings with no step larger than `gap_s`.

    This replaces `boot_id`, which used to mark "the same continuous power-on" and
    was load-bearing in three places: the guard on the GPS-jump check, the pass
    boundaries, and the grouping for the ground-truth residual.

    The label is built from the first timestamp of the stretch rather than a
    counter, so it is stable when earlier data is backfilled or a different date
    range is exported -- a counter would shift and silently move the baseline.
    """
    dt = df.groupby("device_id", observed=True)["event_time"].diff().dt.total_seconds()
    brk = dt.isna() | (dt > gap_s)
    grp = brk.groupby(df["device_id"], observed=True).cumsum()
    first = df.groupby([df["device_id"], grp], observed=True)["event_time"].transform("first")
    return prefix + "_" + df["device_id"].astype(str) + "_" + first.dt.strftime("%Y%m%dT%H%M%SZ")


def _run_length(key: pd.DataFrame | pd.Series, within: pd.Series) -> pd.Series:
    """How many consecutive rows so far have carried this same value, within a group.
    Used to spot a sensor that has frozen rather than failed outright."""
    k = key.astype(str).agg("|".join, axis=1) if isinstance(key, pd.DataFrame) else key.astype(str)
    changed = (k != k.shift()) | (within != within.shift())
    block = changed.cumsum()
    return k.groupby(block).cumcount() + 1


def _in_range(s: pd.Series, bounds: tuple[float, float], inclusive: str = "both") -> pd.Series:
    return s.between(bounds[0], bounds[1], inclusive=inclusive)


def gap_report(df: pd.DataFrame, cfg: Config) -> dict:
    """Completeness measured from the timestamp series alone.

    A **run** is a stretch bounded by gaps longer than `idle_break_s` (30 min, which
    is the longest outage the device is expected to produce). Gaps longer than that
    are treated as "not collecting" -- transit between corridors, a break, overnight
    -- and leave the denominator. Gaps shorter than it are treated as lost data.

    Be honest about the limitation: with no device-status columns, a 35-minute
    connectivity outage is indistinguishable from the rider stopping for 35 minutes.
    The gap histogram is the evidence -- a clump at 1-5 min (connectivity) separate
    from a clump at 15 min and beyond (transits and breaks) -- and a field log of
    planned sessions is what would settle it outright.
    """
    if df.empty:
        return {"runs": 0, "sessions": 0, "observed_rows": 0, "expected_rows": 0,
                "completeness_pct": None, "gaps": {"count": 0, "missing_rows_total": 0,
                                                   "longest_gap_s": None, "median_gap_s": None,
                                                   "by_bucket": {}}}
    d = df.sort_values(["device_id", "event_time"])
    step = d.groupby("device_id", observed=True)["event_time"].diff().dt.total_seconds()
    within_run = step[step.notna() & (step <= cfg.idle_break_s)]
    gaps = within_run[within_run > GRID_S]
    missing = ((gaps / GRID_S) - 1).round().astype(int)

    # expected = what a gap-free run would have contained
    run_id = sessionise(d, cfg.idle_break_s, "R")
    spans = d.groupby(run_id, observed=True)["event_time"].agg(["min", "max", "size"])
    expected = int((((spans["max"] - spans["min"]).dt.total_seconds() / GRID_S).round() + 1).sum())
    observed = int(len(d))

    def bucket(n_missing: int) -> str:
        if n_missing <= 1:
            return "1_sample"
        if n_missing <= 10:
            return "2_10_samples"
        if n_missing <= 60:
            return "5_30_min"
        return "over_30_min"

    buckets: dict[str, int] = {}
    for n in missing:
        buckets[bucket(int(n))] = buckets.get(bucket(int(n)), 0) + 1

    return {
        "runs": int(spans.shape[0]),
        "sessions": int(sessionise(d, cfg.gap_break_s, "S").nunique()),
        "observed_rows": observed,
        "expected_rows": expected,
        "completeness_pct": round(100 * observed / expected, 2) if expected else None,
        "gaps": {
            "count": int(len(gaps)),
            "missing_rows_total": int(missing.sum()),
            "longest_gap_s": float(gaps.max()) if len(gaps) else None,
            "median_gap_s": float(gaps.median()) if len(gaps) else None,
            "by_bucket": buckets,
        },
    }


def run_qc(df: pd.DataFrame, cfg: Config, bbox: tuple[float, float, float, float] | None = None) -> tuple[pd.DataFrame, dict]:
    rep: dict = {"rows_in": int(len(df))}
    df = df.copy()
    if "event_time" not in df:
        df["event_time"] = df["datetime"]

    # ---- identity -----------------------------------------------------------------------
    # (device_id, datetime) is the whole identity: the device samples on a 30 s grid, so the
    # timestamp names the row. There is no sequence number to break a tie, which is exactly
    # why data.quantise() snaps the clock before we get here.
    no_time = df["event_time"].isna()
    rep["identity"] = {"rows_dropped_no_datetime": int(no_time.sum())}
    df = df[~no_time]

    backwards = df.groupby("device_id", observed=True)["event_time"].diff().dt.total_seconds() < 0
    rep["identity"]["non_monotonic_rows"] = int(backwards.sum())

    df = df.sort_values(["device_id", "event_time"], kind="mergesort")
    dup = df.duplicated(["device_id", "event_time"], keep="first")
    # keep the first, never average: averaging two rows in one slot would quietly alter
    # the PM mean and is undefined for a position
    rep["identity"]["duplicate_timestamps_removed"] = int(dup.sum())
    df = df[~dup].reset_index(drop=True)

    off = (epoch_seconds(df["event_time"]) % GRID_S != 0).sum()
    rep["identity"]["rows_off_grid"] = int(off)

    # ---- sessions and runs --------------------------------------------------------------
    # Two thresholds, because they answer different questions. 90 s (three sampling
    # intervals) tolerates exactly one missing sample and breaks on two: that is the right
    # scale for a pass, which covers a 250 m segment in only one to three readings, so
    # averaging across a two-sample hole would fabricate a pass that never happened.
    # 30 min matches the longest modelled outage and separates "lost data" from "not
    # collecting" for the completeness statistics and the ground-truth residual.
    df["session_id"] = sessionise(df, cfg.gap_break_s, "S")
    df["run_id"] = sessionise(df, cfg.idle_break_s, "R")

    # ---- PM validity --------------------------------------------------------------------
    pm25, pm10 = df["pm25"], df["pm10"]
    pm_missing = pm25.isna() | pm10.isna()
    pm_range = _in_range(pm25, cfg.ranges["pm25"], "right") & _in_range(pm10, cfg.ranges["pm10"], "right")
    pm_inverted = pm25 > pm10 * cfg.pm_ratio_tol
    # a stalled PMS repeats its last frame verbatim; with multiplicative sensor noise,
    # this many bit-identical consecutive values cannot happen by chance
    pm_stuck = _run_length(pm25.fillna(-1), df["session_id"]) >= cfg.pm_stuck_n
    df["pm_valid"] = ~pm_missing & pm_range & ~pm_inverted & ~pm_stuck
    # one reason per rejected row, in this order, so the counts add up
    rep["pm"] = {"missing": int(pm_missing.sum()),
                 "out_of_range": int((~pm_range & ~pm_missing).sum()),
                 "pm25_above_pm10": int((pm_inverted & ~pm_missing & pm_range).sum()),
                 "stuck": int((pm_stuck & ~pm_missing & pm_range & ~pm_inverted).sum()),
                 "valid_rows": int(df["pm_valid"].sum())}

    # ---- GPS validity -------------------------------------------------------------------
    lat, lon = df["latitude"], df["longitude"]
    if bbox is None:
        bbox = KIGALI_BBOX
    lat_min, lat_max, lon_min, lon_max = bbox
    gps_missing = lat.isna() | lon.isna()
    null_island = (lat.abs() < 1e-6) & (lon.abs() < 1e-6)      # the classic "no fix" position
    in_area = lat.between(lat_min, lat_max) & lon.between(lon_min, lon_max)
    # A supplied position cannot be a stuck receiver. The frozen check exists to catch a
    # module that latched onto a stale fix and kept repeating it, which is a real failure
    # on a device that moves; a station filled in from its known location repeats the same
    # coordinates by construction, and rejecting it for that would throw away every row a
    # fixed device will ever produce. Only a position the device measured can freeze.
    supplied = (df["position_source"].eq("configured") if "position_source" in df.columns
                else pd.Series(False, index=df.index))
    frozen = (_run_length(df[["latitude", "longitude"]].fillna(-999), df["session_id"]) >= cfg.gps_stuck_n) & ~supplied
    plausible = ~gps_missing & ~null_island & in_area & ~frozen

    # implied speed between consecutive fixes, within one session. The session guard is
    # what boot_id used to do: across a gap the bike has legitimately moved kilometres, so
    # an implied speed there means nothing and would mask a real corruption.
    jump = pd.Series(False, index=df.index)
    g = df[plausible].sort_values(["device_id", "event_time"])
    if len(g) > 1:
        def kmh_to(k):
            same = g["session_id"].eq(g["session_id"].shift(k))
            dist = _haversine_m(g["latitude"].shift(k), g["longitude"].shift(k), g["latitude"], g["longitude"])
            dt = (g["event_time"] - g["event_time"].shift(k)).dt.total_seconds().abs()
            return (dist / dt.replace(0, np.nan) * 3.6).where(same)
        v_prev, v_next = kmh_to(1), kmh_to(-1)
        # a jump is too fast both arriving and leaving (a spike), or too fast arriving at the last fix
        spike = (v_prev > cfg.gps_max_kmh) & ((v_next > cfg.gps_max_kmh) | v_next.isna())
        jump.loc[g.index] = spike.fillna(False)
    df["gps_valid"] = plausible & ~jump
    # one reason per rejected row, in this order, so the counts add up
    rep["gps"] = {"missing": int(gps_missing.sum()),
                  "null_island": int((null_island & ~gps_missing).sum()),
                  "outside_study_area": int((~in_area & ~gps_missing & ~null_island).sum()),
                  "frozen": int((frozen & ~gps_missing & ~null_island & in_area).sum()),
                  "jumps": int(jump.sum()),
                  "valid_rows": int(df["gps_valid"].sum())}

    # ---- weather validity ---------------------------------------------------------------
    # Only temperature and humidity are features, so only those two gate weather_valid.
    # Pressure is the sharpest signal of a failed BME280 -- at Kigali's altitude a healthy
    # one reads ~825-856 hPa, a failed one reads 0 or a sea-level 1013 -- so it is counted
    # as evidence but does not drop a row whose temperature and humidity are fine.
    temp_ok = _in_range(df["temperature"], cfg.ranges["temperature"])
    rh_ok = _in_range(df["humidity"], cfg.ranges["humidity"])
    press_ok = _in_range(df["pressure"], cfg.ranges["pressure"])
    df["weather_valid"] = temp_ok & rh_ok
    rep["weather"] = {"temp_out_of_range": int((~temp_ok).sum()), "rh_out_of_range": int((~rh_ok).sum()),
                      "pressure_out_of_range": int((~press_ok).sum()),
                      "valid_rows": int(df["weather_valid"].sum())}

    # ---- gases: range-checked for the record, never used to drop a row -------------------
    rep["gases"] = {f"{g_}_out_of_range": int((~_in_range(df[g_], cfg.ranges[g_]) & df[g_].notna()).sum())
                    for g_ in ("so2", "co2", "co", "no2")}

    # ---- coverage and thresholds --------------------------------------------------------
    rep["coverage"] = gap_report(df, cfg)
    rep["thresholds"] = {"sampling_s": GRID_S, "gap_break_s": cfg.gap_break_s,
                         "idle_break_s": cfg.idle_break_s, "pm_ratio_tol": cfg.pm_ratio_tol,
                         "pm_stuck_n": cfg.pm_stuck_n, "gps_stuck_n": cfg.gps_stuck_n,
                         "gps_max_kmh": cfg.gps_max_kmh, "snap_max_m": cfg.snap_max_m,
                         "bbox": list(bbox), "ranges": {k: list(v) for k, v in cfg.ranges.items()}}

    rep["rows_out"] = int(len(df))
    rep["pm_valid_rows"] = int(df["pm_valid"].sum())
    rep["pm_and_gps_valid_rows"] = int((df["pm_valid"] & df["gps_valid"]).sum())
    return df, rep
