"""Training examples and features.

Unit of prediction: a *pass* = the mean PM2.5 of consecutive valid readings while the
motorbike is on one 250 m road segment. For horizon h, a pass at time T is predicted
from information available at the cutoff T - h only:

  recent state   - device readings in the 15 min / 60 min / 24 h / 7 days before the cutoff (anywhere),
                   the latest reading and its age
  this place     - last pass on this segment before the cutoff and its age; the segment's
                   typical level and its typical level for this time of day (target encoding,
                   fitted on the training period only)
  weather        - device temperature / humidity in the hour before the cutoff
  target time    - hour (cyclic), weekday, weekend, rush hour, rainy season (no month feature)
  place          - corridor, position along it, segment centre, distance to the segment

The same FeatureBuilder serves live forecasts: cutoff = now, place = any lat/lon.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .geo import SegmentIndex

FEATURES = [
    "recent_mean_15m", "recent_mean_60m", "recent_n_60m", "last_value", "last_age_min", "prev24h_mean",
    "recent_mean_7d", "seg_last_value", "seg_last_age_h", "seg_te", "seghour_te",
    "temp_last", "rh_last",
    "hour_sin", "hour_cos", "dow", "weekend", "rush", "rainy_season",
    "seg_pos", "seg_lat", "seg_lon", "dist_to_segment_m",
]
LOG_FEATURES = ["recent_mean_15m", "recent_mean_60m", "last_value", "prev24h_mean", "recent_mean_7d",
                "seg_last_value", "seg_te", "seghour_te", "last_age_min", "seg_last_age_h"]
AGE_CAP_MIN = 7 * 24 * 60       # "no reading for a week or more"


_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def unix_seconds(t) -> np.ndarray:
    """Whole seconds since 1970 for timezone-aware timestamps, whatever pandas' internal unit
    (pandas 2 uses nanoseconds, pandas 3 often microseconds)."""
    t = pd.to_datetime(t, utc=True)
    return np.asarray((t - _EPOCH) // pd.Timedelta(seconds=1), dtype=np.int64)


def hour_band(hour) -> np.ndarray:
    h = np.asarray(hour)
    return np.select([h < 11, h < 14, h < 17], [0, 1, 2], 3)      # 08-11, 11-14, 14-17, 17-21


# ----------------------------------------------------------------------------------- passes
def build_passes(df: pd.DataFrame, tz: str, gap_break_s: float = 90.0) -> pd.DataFrame:
    r = df[df["pm_valid"] & df["on_route"]].sort_values(["device_id", "event_time"])
    # A pass ends when the segment changes, the device changes, or the readings stop for
    # longer than one missing sample. The gap test is computed on the *filtered* rows, so a
    # stretch dropped for invalid PM or for being off-route also ends the pass -- under the
    # old boot_id rule a ten-minute hole inside one segment silently merged into one pass.
    gap = r.groupby("device_id", observed=True)["event_time"].diff().dt.total_seconds()
    new = ((r["segment_id"] != r["segment_id"].shift())
           | (r["device_id"] != r["device_id"].shift())
           | (r["session_id"] != r["session_id"].shift())
           | (gap > gap_break_s))
    r = r.assign(pass_no=new.cumsum())
    p = r.groupby("pass_no").agg(
        session_id=("session_id", "first"), run_id=("run_id", "first"), device_id=("device_id", "first"),
        segment_id=("segment_id", "first"), corridor_id=("corridor_id", "first"),
        time=("event_time", lambda s: s.min() + (s.max() - s.min()) / 2),
        pm25=("pm25", "mean"), n=("pm25", "size"),
    ).reset_index(drop=True)
    local = p["time"].dt.tz_convert(tz)
    p["date_local"] = local.dt.date
    p["hour_local"] = local.dt.hour + local.dt.minute / 60
    p["band"] = hour_band(local.dt.hour)
    return p.sort_values("time").reset_index(drop=True)


def split_passes(p: pd.DataFrame, cfg) -> pd.Series:
    """Chronological train / validation / test split by target time, as fractions of the passes
    (thesis: 70 / 15 / 15). Cuts fall on whole local days, so no day is shared between two
    splits: the leave-same-day-out encodings and a day's weather both rely on that."""
    s = pd.Series("none", index=p.index)
    if p.empty:
        return s
    per_day = p.groupby("date_local").size().sort_index()
    share = per_day.cumsum() / per_day.sum()
    val_from = cfg.train_frac
    test_from = cfg.train_frac + cfg.val_frac
    # a day belongs to the split in which it *ends*; the first day always trains
    day_split = pd.Series(np.select([share <= val_from + 1e-9, share <= test_from + 1e-9], ["train", "val"], "test"),
                          index=per_day.index)
    day_split.iloc[0] = "train"
    return p["date_local"].map(day_split).fillna("none")


def split_ranges(p: pd.DataFrame) -> dict:
    """The local dates each split actually covers, for the model card and the thesis."""
    out = {}
    for k in ("train", "val", "test"):
        d = p.loc[p["split"] == k, "date_local"]
        out[k] = {"from": str(d.min()), "to": str(d.max()), "days": int(d.nunique()), "passes": int(len(d))} \
            if len(d) else None
    return out


# -------------------------------------------------------------------------------- encodings
@dataclass
class Encodings:
    global_mean: float
    seg: dict                 # segment -> smoothed mean PM2.5
    seghour: dict             # "segment|band" -> smoothed mean PM2.5
    seg_sum: dict             # for leave-same-day-out on the fitting period
    seg_n: dict
    segday_sum: dict
    segday_n: dict
    sh_sum: dict
    sh_n: dict
    shday_sum: dict
    shday_n: dict
    k: float

    def to_json(self) -> dict:
        return {"global_mean": self.global_mean, "seg": self.seg, "seghour": self.seghour, "k": self.k}


def fit_encodings(p: pd.DataFrame, k: float) -> Encodings:
    g = float(p["pm25"].mean())
    s = p.groupby("segment_id")["pm25"].agg(["sum", "count"])
    sd = p.groupby(["segment_id", "date_local"])["pm25"].agg(["sum", "count"])
    sh = p.groupby(["segment_id", "band"])["pm25"].agg(["sum", "count"])
    shd = p.groupby(["segment_id", "band", "date_local"])["pm25"].agg(["sum", "count"])
    seg = ((s["sum"] + k * g) / (s["count"] + k)).to_dict()
    seghour = {f"{a}|{b}": float((r["sum"] + k * seg[a]) / (r["count"] + k)) for (a, b), r in sh.iterrows()}
    return Encodings(g, {a: float(v) for a, v in seg.items()}, seghour,
                     s["sum"].to_dict(), s["count"].to_dict(),
                     {f"{a}|{d}": v for (a, d), v in sd["sum"].items()}, {f"{a}|{d}": v for (a, d), v in sd["count"].items()},
                     {f"{a}|{b}": v for (a, b), v in sh["sum"].items()}, {f"{a}|{b}": v for (a, b), v in sh["count"].items()},
                     {f"{a}|{b}|{d}": v for (a, b, d), v in shd["sum"].items()},
                     {f"{a}|{b}|{d}": v for (a, b, d), v in shd["count"].items()}, k)


def encode(enc, segments, bands, dates=None) -> tuple[np.ndarray, np.ndarray]:
    """Segment and segment x time-of-day typical levels. With `dates` (rows from the fitting
    period) the row's own day is left out, so a training target never encodes itself."""
    get = (lambda n: enc[n]) if isinstance(enc, dict) else (lambda n: getattr(enc, n))  # saved JSON or fitted
    k, g, seg_map, sh_map = get("k"), get("global_mean"), get("seg"), get("seghour")
    te, she = np.empty(len(segments)), np.empty(len(segments))
    for i, (s, b) in enumerate(zip(segments, bands)):
        key = f"{s}|{int(b)}"
        if dates is None:
            te[i] = seg_map.get(s, g)
            she[i] = sh_map.get(key, te[i])
        else:
            d = dates[i]
            n = enc.seg_n.get(s, 0) - enc.segday_n.get(f"{s}|{d}", 0)
            sm = enc.seg_sum.get(s, 0.0) - enc.segday_sum.get(f"{s}|{d}", 0.0)
            te[i] = (sm + k * g) / (n + k)
            n2 = enc.sh_n.get(key, 0) - enc.shday_n.get(f"{key}|{d}", 0)
            sm2 = enc.sh_sum.get(key, 0.0) - enc.shday_sum.get(f"{key}|{d}", 0.0)
            she[i] = (sm2 + k * te[i]) / (n2 + k)
    return te, she


# ---------------------------------------------------------------------------------- context
class Context:
    """Everything known up to some moment: valid PM readings, weather readings and passes."""

    def __init__(self, df: pd.DataFrame, passes: pd.DataFrame):
        pm = df[df["pm_valid"]].sort_values("event_time")
        self.t = unix_seconds(pm["event_time"])
        self.y = pm["pm25"].to_numpy(float)
        self.cs = np.concatenate([[0.0], np.cumsum(self.y)])
        w = df[df["weather_valid"]].sort_values("event_time")
        self.wt = unix_seconds(w["event_time"])
        self.temp, self.rh = w["temperature"].to_numpy(float), w["humidity"].to_numpy(float)
        self.passes = passes                     # the time-series models build their hourly series from these
        self.pass_t, self.pass_y = {}, {}
        for s, g in passes.sort_values("time").groupby("segment_id"):
            self.pass_t[s] = unix_seconds(g["time"])
            self.pass_y[s] = g["pm25"].to_numpy(float)

    def _window(self, c, seconds):
        hi = np.searchsorted(self.t, c, side="right")
        lo = np.searchsorted(self.t, c - seconds, side="right")
        n = hi - lo
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(n > 0, (self.cs[hi] - self.cs[lo]) / np.maximum(n, 1), np.nan)
        return mean, n

    def state(self, cutoff_s: np.ndarray) -> dict:
        c = np.asarray(cutoff_s, np.int64)
        hi = np.searchsorted(self.t, c, side="right")
        has = hi > 0
        last_v = np.where(has, self.y[np.maximum(hi - 1, 0)], np.nan)
        last_age = np.where(has, (c - self.t[np.maximum(hi - 1, 0)]) / 60, np.nan)
        m15, _ = self._window(c, 900)
        m60, n60 = self._window(c, 3600)
        m24, _ = self._window(c, 86400)
        m7d, _ = self._window(c, 7 * 86400)          # current overall level (season) without a month feature
        wi = np.searchsorted(self.wt, c, side="right") - 1
        fresh = (wi >= 0) & ((c - self.wt[np.maximum(wi, 0)]) <= 3600) if len(self.wt) else np.zeros(len(c), bool)
        temp = np.where(fresh, self.temp[np.maximum(wi, 0)], np.nan) if len(self.wt) else np.full(len(c), np.nan)
        rh = np.where(fresh, self.rh[np.maximum(wi, 0)], np.nan) if len(self.wt) else np.full(len(c), np.nan)
        return {"recent_mean_15m": m15, "recent_mean_60m": m60, "recent_n_60m": n60,
                "last_value": last_v, "last_age_min": last_age, "prev24h_mean": m24, "recent_mean_7d": m7d,
                "temp_last": temp, "rh_last": rh, "has_history": has}

    def segment_last(self, segments, cutoff_s) -> tuple[np.ndarray, np.ndarray]:
        c = np.asarray(cutoff_s, np.int64)
        val, age = np.full(len(c), np.nan), np.full(len(c), np.nan)
        segs = np.asarray(segments, dtype=object)
        for s in pd.unique(segs):
            if s not in self.pass_t:
                continue
            idx = np.where(segs == s)[0]
            j = np.searchsorted(self.pass_t[s], c[idx], side="right") - 1
            ok = j >= 0
            val[idx[ok]] = self.pass_y[s][j[ok]]
            age[idx[ok]] = (c[idx[ok]] - self.pass_t[s][j[ok]]) / 3600
        return val, age


def time_features(target_utc: pd.Series | pd.DatetimeIndex, tz: str) -> pd.DataFrame:
    t = pd.DatetimeIndex(target_utc).tz_convert(tz)
    h = t.hour + t.minute / 60
    wd = t.dayofweek
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
        "dow": wd, "weekend": (wd >= 5).astype(int),
        "rush": ((wd < 5) & (((h >= 7) & (h < 9)) | ((h >= 17) & (h < 19)))).astype(int),
        "rainy_season": t.month.isin([3, 4, 5, 9, 10, 11]).astype(int),
        "band": hour_band(t.hour),
    })


def build_features(ctx: Context, enc, index: SegmentIndex, *, target_utc, cutoff_utc, segment_ids=None,
                   lat=None, lon=None, dates_for_loo=None, tz="Africa/Kigali") -> pd.DataFrame:
    """Feature table for many (place, target time, cutoff) examples. Give either segment_ids
    (training: the pass's own segment) or lat/lon (live: any coordinates)."""
    target_utc = pd.DatetimeIndex(pd.to_datetime(target_utc, utc=True))
    c = unix_seconds(cutoff_utc)
    if segment_ids is not None:
        segs = index.seg.set_index("segment_id").loc[list(segment_ids)]
        place = index.place_features(segs["mid_lat"].to_numpy(), segs["mid_lon"].to_numpy())
        place["dist_to_segment_m"] = 0.0
    else:
        place = index.place_features(lat, lon)
    tf = time_features(target_utc, tz)
    st = ctx.state(c)
    seg_last, seg_age = ctx.segment_last(place["segment_id"].to_numpy(), c)
    te, she = encode(enc, place["segment_id"].to_numpy(), tf["band"].to_numpy(), dates_for_loo)
    X = pd.DataFrame({
        **{k: st[k] for k in ("recent_mean_15m", "recent_mean_60m", "recent_n_60m", "last_value",
                              "last_age_min", "prev24h_mean", "recent_mean_7d", "temp_last", "rh_last")},
        "seg_last_value": seg_last, "seg_last_age_h": seg_age, "seg_te": te, "seghour_te": she,
    })
    for col in ("hour_sin", "hour_cos", "dow", "weekend", "rush", "rainy_season"):
        X[col] = tf[col].to_numpy()
    for col in ["seg_pos", "seg_lat", "seg_lon", "dist_to_segment_m"] + [f"corridor_{k}" for k in index.corridors]:
        X[col] = place[col].to_numpy()
    X["last_age_min"] = X["last_age_min"].clip(upper=AGE_CAP_MIN)
    X["seg_last_age_h"] = X["seg_last_age_h"].clip(upper=AGE_CAP_MIN / 60)
    # Not features (feature_columns leaves them out): the time-series models forecast from the
    # cutoff to the target, so they need both moments. Columns rather than attrs, because
    # attrs do not follow the row filtering done on the table afterwards.
    X["_cutoff_s"] = c
    X["_target_s"] = unix_seconds(target_utc)
    X.attrs["segment_id"] = place["segment_id"].to_numpy()
    X.attrs["corridor_id"] = place["corridor_id"].to_numpy()
    X.attrs["has_history"] = st["has_history"]
    return X


def feature_columns(index: SegmentIndex) -> list[str]:
    return FEATURES + [f"corridor_{k}" for k in index.corridors]


@dataclass
class Imputer:
    """Training medians for missing values; ages default to 'very old'."""
    medians: dict

    @classmethod
    def fit(cls, X: pd.DataFrame) -> "Imputer":
        med = X.median(numeric_only=True).to_dict()
        med["last_age_min"] = AGE_CAP_MIN
        med["seg_last_age_h"] = AGE_CAP_MIN / 60
        med["recent_n_60m"] = 0
        return cls({k: float(v) if pd.notna(v) else 0.0 for k, v in med.items()})

    def transform(self, X: pd.DataFrame, cols: list[str]) -> np.ndarray:
        M = X[cols].copy()
        for c in ("recent_mean_15m", "recent_mean_60m", "last_value", "prev24h_mean", "recent_mean_7d", "seg_last_value"):
            # missing recent values: fall back to the place's typical level, not a global median
            M[c] = M[c].fillna(M["seghour_te"])
        M = M.fillna(self.medians)
        for c in LOG_FEATURES:
            M[c] = np.log1p(M[c].clip(lower=0))
        return M.to_numpy(float)
