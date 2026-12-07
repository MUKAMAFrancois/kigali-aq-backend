"""What each endpoint computes. Field names follow the dashboard's API contract."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from aqml.features import build_passes
from aqml.geo import snap_readings
from aqml.qc import gap_report, run_qc

from .cache import cache
from aqml.data import OPTIONAL_COLUMNS
from .store import READING_COLUMNS, clean_json

log = logging.getLogger("aq.api")
CORRIDOR_NAMES = {"C1": "Nyabugogo – Gikomero", "C2": "Kimironko – Remera", "C3": "Downtown – Kicukiro",
                  "C4": "Nyamirambo – Nyarugenge", "C5": "Kicukiro – Masaka"}
LIVE_FIELDS = ["datetime", "corridor", "latitude", "longitude", "pm25", "pm10",
               "so2", "co2", "co", "no2", "temperature", "humidity", "pressure"]


class NotFound(Exception):
    pass


def utcnow() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc))


def _fix_rate(df: pd.DataFrame) -> float | None:
    """Share of readings whose position the device measured itself.

    position_source is derived by _mark_position_source, never stored. None, not 0.0,
    when it could not be derived (no configured position to compare against):
    reporting zero fixes would be as wrong as reporting all of them.
    """
    if "position_source" not in df.columns:
        return None
    return r((df["position_source"] == "gps").mean(), 3)


def r(v, d=1):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v) else round(float(v), d)


def _pair_scores(points: list[dict]) -> dict:
    """Accuracy of one horizon's recorded forecasts. `pending` counts the ones whose
    target time is still in the future and so cannot be scored yet."""
    e = np.array([p["error"] for p in points if p["error"] is not None], dtype=float)
    pending = sum(1 for p in points if p["observed"] is None)
    if not e.size:
        return {"n": 0, "pending": pending, "MAE": None, "RMSE": None, "bias": None, "PI90_coverage": None}
    scored = [p for p in points if p["observed"] is not None and p["lower"] is not None]
    cov = np.mean([p["lower"] <= p["observed"] <= p["upper"] for p in scored]) if scored else None
    return {"n": int(e.size), "pending": pending, "MAE": r(np.abs(e).mean(), 2),
            "RMSE": r(np.sqrt((e ** 2).mean()), 2), "bias": r(e.mean(), 2), "PI90_coverage": r(cov, 3)}


def _best_available(points: list[dict]) -> list[dict]:
    """One forecast per target time: the one made with the shortest lead.

    Several horizons aim at the same moment — a target two hours out was forecast
    once at a 6 h lead and again, later, at a 1 h lead. The 1 h one is the better
    answer, because it was made with more of the record in hand, so that is the one
    the single line shows.

    What this buys is a line whose meaning does not change across the chart while
    its *quality* honestly does. Left of now there is almost always a short-lead
    forecast, so the line is tight and the interval narrow. Right of now the short
    leads run out one by one — past now + 1 h only the 6 h forecast is left, past
    now + 6 h only the 12 h, and so on — so the lead grows with distance and the
    interval widens by itself. That widening is the real uncertainty of forecasting
    further ahead, not a drawing convention.
    """
    best: dict = {}
    for p in points:
        t = p["target_time"]
        if t not in best or p["lead_h"] < best[t]["lead_h"]:
            best[t] = p
    return sorted(best.values(), key=lambda p: p["target_time"])


class ApiService:
    def __init__(self, settings, store, models, geometry: list[dict]):
        self.s, self.store, self.models, self.geometry = settings, store, models, geometry

    # ------------------------------------------------------------------ helpers
    @property
    def model(self):
        return self.models.get()

    def _qc(self, raw: pd.DataFrame) -> pd.DataFrame:
        fc = self.model.forecaster
        df, _ = run_qc(self._mark_position_source(raw), fc.cfg, bbox=fc.index.bbox(fc.cfg.gps_bbox_margin_deg))
        return df

    def _mark_position_source(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Tell measured positions from filled-in ones, without a column in the table.

        The readings table stays exactly the proposal's 14 columns, so it cannot say which
        positions the database trigger supplied. A filled row carries the configured
        coordinates exactly, to the 7th decimal; a real GPS fix lands on them by chance
        about as often as twice on the same centimetre. So on the live device, a row at
        exactly the configured position is 'configured', any other position is 'gps', and
        no position is null. Derived here, in memory, and never written back.

        Without a configured position nothing can be told apart and the frame is returned
        untouched, so position_fix_rate answers "unknown" rather than guessing.
        """
        fixed = self._configured_position()
        if fixed is None or raw.empty:
            return raw
        df = raw.copy()
        has = df["latitude"].notna() & df["longitude"].notna()
        lat = pd.to_numeric(df["latitude"], errors="coerce").to_numpy(dtype=float)
        lon = pd.to_numeric(df["longitude"], errors="coerce").to_numpy(dtype=float)
        at_station = (has & df["device_id"].eq(self.s.device_id)
                      & np.isclose(lat, fixed[0], rtol=0, atol=1e-7)
                      & np.isclose(lon, fixed[1], rtol=0, atol=1e-7))
        src = pd.Series(pd.NA, index=df.index, dtype="string")
        src[has] = "gps"
        src[at_station] = "configured"
        df["position_source"] = src
        return df

    def device_readings(self, device_id: str, minutes: float, now=None) -> pd.DataFrame:
        now = now or utcnow()
        raw = self.store.fetch_readings([device_id], start=now - pd.Timedelta(minutes=minutes + 15), end=now)
        if raw.empty:
            return raw.assign(event_time=pd.Series(dtype="datetime64[ns, UTC]"))
        df = self._qc(raw)
        return df[(df["event_time"] >= now - pd.Timedelta(minutes=minutes)) & (df["event_time"] <= now)]

    def last_reading(self, device_id: str) -> pd.Series:
        df = self.device_readings(device_id, 120)
        if df.empty:
            raw = self.store.fetch_readings([device_id], limit=5, newest_first=True)
            if raw.empty:
                raise NotFound(f"no readings for device {device_id}")
            df = self._qc(raw)
        return df.sort_values("event_time").iloc[-1]

    def history_passes(self) -> pd.DataFrame:
        def build():
            now = utcnow()
            raw = self.store.fetch_readings(self.s.history_device_ids, start=now - pd.Timedelta(days=self.s.history_days), end=now)
            if raw.empty:
                return pd.DataFrame(columns=["segment_id", "corridor_id", "pm25", "hour_local", "date_local"])
            df = snap_readings(self._qc(raw), self.model.forecaster.index, self.model.forecaster.cfg.snap_max_m)
            return build_passes(df, self.s.timezone, self.model.forecaster.cfg.gap_break_s)
        return cache.get_or_set(("passes", self.model.version), self.s.cache_seconds_history, build)

    def _configured_position(self) -> tuple[float, float] | None:
        """The station's position from configuration, when both halves are set."""
        if self.s.device_lat is None or self.s.device_lon is None:
            return None
        return self.s.device_lat, self.s.device_lon

    def _location(self, lat, lon) -> dict:
        idx = self.model.forecaster.index
        i, d = idx.nearest([lat], [lon])
        seg = idx.seg.iloc[i[0]]
        return {"lat": r(lat, 6), "lon": r(lon, 6), "segment_id": seg["segment_id"], "corridor_id": seg["corridor_id"],
                "corridor_name": CORRIDOR_NAMES.get(seg["corridor_id"], seg["corridor_id"]),
                "dist_to_segment_m": r(d[0], 0), "location_name": self.s.device_location_name or None}

    # ------------------------------------------------------------------ endpoints
    def health(self) -> dict:
        ok = cache.get_or_set("ping", 60, lambda: self._ping())
        cur = self.models.current
        return {"status": "ok" if ok and cur else "degraded",
                "model_version": cur.version if cur else "unavailable",
                "model_error": None if cur else self.models.error,
                "supabase": "ok" if ok else "error", "time": utcnow().isoformat()}

    def _ping(self) -> bool:
        try:
            return self.store.ping()
        except Exception:
            return False

    def model_card(self) -> dict:
        m = self.model
        c = m.forecaster.card
        return {**{k: c.get(k) for k in ("model_version", "trained_at_utc", "horizons_h", "observed_hours_local", "chosen",
                                          "splits", "unit_of_prediction", "notes")},
                "source": m.source, "loaded_at": m.loaded_at}

    def device_status(self, device_id: str) -> dict:
        last = self.last_reading(device_id)
        seen = last["event_time"]
        g = self.device_readings(device_id, 120)
        g = g[g["gps_valid"]] if not g.empty else g
        lat, lon = (g["latitude"].iloc[-1], g["longitude"].iloc[-1]) if len(g) else (last["latitude"], last["longitude"])
        out = {"device_id": device_id, "last_seen": seen.isoformat(),
               "seconds_since": r((utcnow() - seen).total_seconds(), 0)}
        out["status"] = "online" if out["seconds_since"] < 120 else "stale" if out["seconds_since"] <= 900 else "offline"
        fixed = self._configured_position()
        if pd.notna(lat):
            # a row the trigger filled in has a usable position the device never measured
            # Same row the position came from: the newest valid fix in the last two hours,
            # or, for a device that has gone quiet, its last stored reading.
            src = (g["position_source"].iloc[-1] if len(g) and "position_source" in g.columns
                   else last.get("position_source"))
            out.update(self._location(lat, lon), position_source=src if isinstance(src, str) else "gps")
        elif fixed:
            # No fix in two hours of readings, but the station is not going anywhere.
            out.update(self._location(*fixed), position_source="configured")
        else:
            out.update({"lat": None, "lon": None, "position_source": None})
        return out

    def latest_readings(self, device_id: str, minutes: int) -> dict:
        df = self.device_readings(device_id, minutes).sort_values("event_time")
        return {"device_id": device_id, "readings": [clean_json(x) for x in df[LIVE_FIELDS].to_dict("records")]}

    def segments(self) -> dict:
        p = self.history_passes()
        obs = p.groupby("segment_id")["pm25"].agg(["mean", "size"]) if len(p) else pd.DataFrame(columns=["mean", "size"])
        return {"segments": [{**g, "observed_mean": r(obs["mean"].get(g["segment_id"], np.nan)),
                              "observed_n": int(obs["size"].get(g["segment_id"], 0))} for g in self.geometry]}

    def _bucket(self) -> pd.Timestamp:
        return utcnow().floor("5min")

    def forecast_all(self, device_id: str, lat=None, lon=None) -> dict:
        gen = self._bucket()
        key = ("fc_all", self.model.version, device_id, None if lat is None else round(lat, 4), None if lon is None else round(lon, 4), gen)
        return cache.get_or_set(key, self.s.cache_seconds_forecast, lambda: self._forecast_all(device_id, lat, lon, gen))

    def _forecast_all(self, device_id, lat, lon, gen) -> dict:
        m = self.model
        raw = self.store.fetch_readings([device_id], start=gen - pd.Timedelta(days=8), end=gen)
        if raw.empty:
            raise NotFound(f"no recent readings for device {device_id}")
        # Passing lat/lon overrides whatever the readings say, so the configured position is a
        # fallback and never a default: it is used only once the forecaster has looked and found
        # no usable fix. That covers coordinates that are missing and ones QC threw out (null
        # island, outside the study area), which a "are they null?" test ahead of time would not.
        try:
            t = m.forecaster.forecast(raw, lat=lat, lon=lon, now=gen)
        except ValueError as e:
            fixed = self._configured_position()
            if lat is not None or lon is not None or not fixed or "GPS" not in str(e):
                raise
            log.info("no usable fix for %s; forecasting at the configured position", device_id)
            t = m.forecaster.forecast(raw, lat=fixed[0], lon=fixed[1], now=gen)
        loc = self._location(t["lat"].iloc[0], t["lon"].iloc[0])
        forecasts = [{"horizon_h": int(x.horizon_h), "target_time": x.target_time.isoformat(),
                      "predicted_pm25": r(x.predicted_pm25), "lower": r(x.lower), "upper": r(x.upper),
                      "aqi_category": x.aqi_category, "model": x.model, "in_observed_hours": bool(x.in_observed_hours),
                      "note": x.note} for x in t.itertuples()]
        age = t["input_age_min"].iloc[0]
        out = {"generated_at": gen.isoformat(), "model_version": m.version, "input_age_min": r(age),
               "location": loc, "forecasts": forecasts}
        if self.s.save_predictions:
            try:
                self.store.insert_predictions([{
                    "generated_at": gen, "target_time": f["target_time"], "horizon_h": f["horizon_h"], "device_id": device_id,
                    "lat": loc["lat"], "lon": loc["lon"], "segment_id": loc["segment_id"], "predicted_pm25": f["predicted_pm25"],
                    "lower": f["lower"], "upper": f["upper"], "in_observed_hours": f["in_observed_hours"], "model": f["model"],
                    "model_version": m.version, "input_age_min": out["input_age_min"]} for f in forecasts])
            except Exception as e:
                log.warning("could not save predictions: %s", e)
        return out

    def forecast_map(self, horizon: int, device_id: str) -> dict:
        gen = self._bucket()
        key = ("fc_map", self.model.version, device_id, horizon, gen)
        return cache.get_or_set(key, self.s.cache_seconds_forecast, lambda: self._forecast_map(horizon, device_id, gen))

    def _forecast_map(self, horizon, device_id, gen) -> dict:
        m = self.model
        raw = self.store.fetch_readings([device_id], start=gen - pd.Timedelta(days=8), end=gen)
        if raw.empty:
            raise NotFound(f"no recent readings for device {device_id}")
        t = m.forecaster.forecast_segments(raw, horizon, now=gen)
        target = gen + pd.Timedelta(hours=horizon)
        inside = m.forecaster.in_observed_hours(target)
        h0, h1 = m.forecaster.card.get("observed_hours_local", [8, 21])
        return {"horizon_h": horizon, "generated_at": gen.isoformat(), "target_time": target.isoformat(),
                "model_version": m.version, "in_observed_hours": inside,
                "note": "" if inside else f"Target time is outside the hours the device measures ({h0:02d}:00-{h1:02d}:00); low confidence.",
                "segments": [{"segment_id": x.segment_id, "predicted_pm25": r(x.predicted_pm25), "lower": r(x.lower),
                              "upper": r(x.upper)} for x in t.itertuples()]}

    def metrics_models(self) -> dict:
        mt = self.model.metrics
        return {"models": mt.get("models", []), "leave_one_corridor_out": mt.get("leave_one_corridor_out", [])}

    def metrics_live(self, device_id: str, hours: int = 24) -> dict:
        now = utcnow()
        p = self.store.fetch_predictions(device_id, now - pd.Timedelta(hours=hours), now - pd.Timedelta(minutes=5))
        pairs = []
        if len(p):
            p = p[p["horizon_h"] == 1]
            df = self.device_readings(device_id, hours * 60 + 15, now)
            df = df[df["pm_valid"]] if len(df) else df
            for x in p.itertuples():
                w = df[(df["event_time"] - x.target_time).abs() <= pd.Timedelta(minutes=5)] if len(df) else df
                if len(w):
                    pairs.append({"target_time": x.target_time.isoformat(), "horizon_h": 1,
                                  "predicted": r(x.predicted_pm25), "observed": r(w["pm25"].mean())})
        mae = float(np.mean([abs(a["predicted"] - a["observed"]) for a in pairs])) if pairs else None
        return {"device_id": device_id, "pairs": pairs, "summary": {"n": len(pairs), "MAE": r(mae, 2)}}

    def forecast_history(self, device_id: str, hours: float = 24, ahead: float = 24) -> dict:
        """Every forecast recorded over the last `hours`, lined up against what the
        device actually measured at each target time.

        Predictions whose target time has not arrived yet come back with
        `observed: null`, so a single chart runs from `hours` in the past to `ahead`
        hours into the future without a second request.

        `hours` is fractional: a 10-minute window is 1/6, which is what watching a
        device that has just been switched on calls for.
        """
        now = utcnow()
        preds = self.store.fetch_predictions(device_id, now - pd.Timedelta(hours=hours),
                                             now + pd.Timedelta(hours=ahead))
        df = self.device_readings(device_id, hours * 60, now)
        df = df[df["pm_valid"]] if len(df) else df

        # Short windows show the 30 s cadence as it is; long ones would be a smear of
        # several thousand points, so they are averaged down. Predictions sit on a
        # 5-minute bucket (_bucket), which is the coarsest the measured line ever gets.
        rule = "30s" if hours <= 1 else "1min" if hours <= 6 else "5min"
        observed = []
        if len(df):
            b = df.set_index("event_time")["pm25"].resample(rule).mean().dropna()
            observed = [{"time": t.isoformat(), "pm25": r(v)} for t, v in b.items()]

        def measured_at(t):
            w = df[(df["event_time"] - t).abs() <= pd.Timedelta(minutes=5)] if len(df) else df
            return r(w["pm25"].mean()) if len(w) else None

        series, summary = [], []
        for h in (sorted(preds["horizon_h"].unique()) if len(preds) else []):
            points = []
            for x in preds[preds["horizon_h"] == h].sort_values("target_time").itertuples():
                obs = measured_at(x.target_time) if x.target_time <= now else None
                points.append({"target_time": x.target_time.isoformat(), "generated_at": x.generated_at.isoformat(),
                               "horizon_h": int(h),
                               "lead_h": r((x.target_time - x.generated_at).total_seconds() / 3600, 2),
                               "predicted": r(x.predicted_pm25), "lower": r(x.lower), "upper": r(x.upper),
                               "observed": obs,
                               "error": None if obs is None else r(x.predicted_pm25 - obs, 2)})
            series.append({"horizon_h": int(h), "points": points})
            summary.append({"horizon_h": int(h), **_pair_scores(points)})

        # The chart draws this one, not the per-horizon series: a single forecast line
        # running the whole width, past and future. The series above stay for the
        # per-horizon accuracy table and for anyone reading the API directly.
        track = _best_available([p for s in series for p in s["points"]])
        return {"device_id": device_id, "generated_at": now.isoformat(), "hours": hours, "ahead_h": ahead,
                "bin": rule,
                "observed": observed, "track": track, "track_scores": _pair_scores(track),
                "series": series, "summary": summary}

    # Windows the export offers. "all" is bounded by HISTORY_DAYS rather than being
    # truly unbounded: the table also holds the training series, and an export that
    # silently grew to every row ever stored would be a surprise on a free plan.
    EXPORT_RANGES = {"1d": 1, "1w": 7, "1m": 31, "all": None}

    def export_readings(self, device_id: str, range_key: str = "1d") -> tuple[str, str]:
        """Readings as CSV text, with the filename to offer it under.

        Deliberately the raw rows, not the QC'd ones the charts use. An export is for
        working on the data elsewhere — a spreadsheet, R, a supervisor's inbox — and
        the first question asked of it is usually about the readings the dashboard
        chose not to draw. Filtering here would answer that question by hiding it.

        Both times are written: `datetime` in UTC exactly as stored, and
        `datetime_kigali` beside it. Storage is UTC on purpose, but a column of UTC
        alone invites someone to read 15:35 as an afternoon figure when the device
        recorded it at 17:35 local, and that error is invisible once the file has
        been opened in Excel and the timezone forgotten.
        """
        if range_key not in self.EXPORT_RANGES:
            raise NotFound(f"unknown range {range_key!r}; use one of {', '.join(self.EXPORT_RANGES)}")
        now = utcnow()
        days = self.EXPORT_RANGES[range_key] or self.s.history_days
        df = self.store.fetch_readings([device_id], start=now - pd.Timedelta(days=days), end=now)

        # The export is the table's columns. position_source is derived in memory by
        # _mark_position_source and never stored, so it is not part of the export.
        cols = list(READING_COLUMNS) + [c for c in OPTIONAL_COLUMNS if c in df.columns]
        if df.empty:
            df = pd.DataFrame(columns=cols)
        out = df[cols].copy()
        local = pd.to_datetime(out["datetime"], utc=True).dt.tz_convert(self.s.timezone)
        out.insert(cols.index("datetime") + 1, "datetime_kigali", local.dt.strftime("%Y-%m-%d %H:%M:%S"))
        name = f"{device_id}_{range_key}_{now.strftime('%Y%m%d-%H%M')}.csv"
        return out.to_csv(index=False, lineterminator="\n"), name

    def diurnal(self) -> dict:
        p = self.history_passes()
        out = {}
        for c, g in p.groupby("corridor_id"):
            a = g.groupby(g["hour_local"].astype(int))["pm25"].agg(["median", "count"])
            out[c] = [{"hour": int(h), "median": r(v["median"]), "n": int(v["count"])} for h, v in a.iterrows()]
        return {"corridors": out}

    def daily(self) -> dict:
        p = self.history_passes()
        a = p.groupby([p["date_local"].astype(str), "corridor_id"])["pm25"].agg(["mean", "count"]) if len(p) else []
        return {"rows": [{"date": d, "corridor_id": c, "mean": r(v["mean"]), "n": int(v["count"])} for (d, c), v in a.iterrows()]
                if len(p) else []}

    def top_segments(self, limit: int) -> dict:
        p = self.history_passes()
        if not len(p):
            return {"segments": []}
        a = p.groupby("segment_id")["pm25"].agg(["mean", "size"])
        a = a[a["size"] >= 10].sort_values("mean", ascending=False).head(limit)
        return {"segments": [{"segment_id": k, "corridor_id": k.split("_")[0], "corridor_name": CORRIDOR_NAMES.get(k.split("_")[0]),
                              "mean": r(v["mean"]), "n": int(v["size"])} for k, v in a.iterrows()]}

    def system_health(self, device_id: str) -> dict:
        """Device health measured from the data itself.

        The device no longer reports signal strength, queue depth or sensor flags, so
        reliability is read off the series it produces: how many of the readings that
        should have arrived did arrive, where the holes are, and how many rows carry a
        usable position and usable values. This is the evidence for the reliability half
        of objective 2, and it is honest about its one limit -- a long connectivity
        outage and the rider stopping look the same from here, which is why gaps longer
        than `idle_break_s` are excluded rather than counted as loss.
        """
        from app import __version__
        from aqml.data import GRID_S

        cfg = self.model.forecaster.cfg
        df = self.device_readings(device_id, 60).sort_values("event_time")
        base = {"device_id": device_id, "api_version": __version__, "model_version": self.model.version}
        if df.empty:
            last = self.last_reading(device_id)
            return {**base, "freshness_s": r((utcnow() - last["event_time"]).total_seconds(), 0),
                    "completeness_pct": None, "expected_rows": 0, "observed_rows": 0,
                    "gap_count": 0, "missing_rows": 0, "longest_gap_s": None,
                    "completeness_series": [], "gps_valid_rate": None,
                    "position_fix_rate": None, "flags_last_hour": {}}

        cov = gap_report(df, cfg)
        gaps = cov["gaps"]
        # one point per 5-minute bucket: observed rows against the 10 a gap-free bucket holds
        per_bucket = 300 // GRID_S
        buckets = df.groupby(df["event_time"].dt.floor("5min")).size()
        series = [{"time": t.isoformat(), "completeness": r(min(100.0, 100 * n / per_bucket), 1)}
                  for t, n in buckets.items()]
        return {
            **base,
            "freshness_s": r((utcnow() - df["event_time"].iloc[-1]).total_seconds(), 0),
            "completeness_pct": cov["completeness_pct"],
            "expected_rows": cov["expected_rows"],
            "observed_rows": cov["observed_rows"],
            "gap_count": gaps["count"],
            "missing_rows": gaps["missing_rows_total"],
            "longest_gap_s": gaps["longest_gap_s"],
            "completeness_series": series,
            "gps_valid_rate": r(df["gps_valid"].mean(), 3),
            # Not the same question as gps_valid_rate, and the difference is the point.
            # A stationary device whose rows are filled in from its known location has a
            # usable position on every row, so gps_valid_rate reads 1.0 while the GPS has
            # never once locked. This counts the fixes the device actually reported, which
            # is what the reliability claim in objective 2 rests on.
            "position_fix_rate": _fix_rate(df),
            "flags_last_hour": {"pm_invalid": int((~df["pm_valid"]).sum()),
                                "gps_invalid": int((~df["gps_valid"]).sum()),
                                "weather_invalid": int((~df["weather_valid"]).sum())},
        }
