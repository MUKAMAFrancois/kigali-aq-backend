"""What each endpoint computes. Field names follow the dashboard's API contract."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from aqml.features import build_passes
from aqml.geo import snap_readings
from aqml.qc import run_qc

from .cache import cache
from .store import clean_json

log = logging.getLogger("aq.api")
CORRIDOR_NAMES = {"C1": "Nyabugogo – Gikomero", "C2": "Kimironko – Remera", "C3": "Downtown – Kicukiro",
                  "C4": "Nyamirambo – Nyarugenge", "C5": "Kicukiro – Masaka"}
LIVE_FIELDS = ["sampled_at", "pm1", "pm25", "pm10", "temp_c", "rh_pct", "pressure_hpa", "co_ppm", "no2_ppm", "so2_ppm",
               "co2_ppm", "nh3_ppm", "gps_fix", "lat", "lon", "speed_kmh", "pms_ok", "bme_ok", "gas_warm",
               "gas_fault_mask", "csq", "queue_len", "dropped_total"]


class NotFound(Exception):
    pass


def utcnow() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc))


def r(v, d=1):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v) else round(float(v), d)


class ApiService:
    def __init__(self, settings, store, models, geometry: list[dict]):
        self.s, self.store, self.models, self.geometry = settings, store, models, geometry

    # ------------------------------------------------------------------ helpers
    @property
    def model(self):
        return self.models.get()

    def _qc(self, raw: pd.DataFrame) -> pd.DataFrame:
        df, _ = run_qc(raw, self.model.forecaster.cfg)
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
            return build_passes(df, self.s.timezone)
        return cache.get_or_set(("passes", self.model.version), self.s.cache_seconds_history, build)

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
        lat, lon = (g["lat"].iloc[-1], g["lon"].iloc[-1]) if len(g) else (last["lat"], last["lon"])
        out = {"device_id": device_id, "last_seen": seen.isoformat(),
               "seconds_since": r((utcnow() - seen).total_seconds(), 0)}
        out["status"] = "online" if out["seconds_since"] < 120 else "stale" if out["seconds_since"] <= 900 else "offline"
        out.update(self._location(lat, lon) if pd.notna(lat) else {"lat": None, "lon": None})
        return out

    def latest_readings(self, device_id: str, minutes: int) -> dict:
        df = self.device_readings(device_id, minutes).sort_values("event_time")
        df = df.assign(sampled_at=df["event_time"])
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
        t = m.forecaster.forecast(raw, lat=lat, lon=lon, now=gen)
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
        from app import __version__
        df = self.device_readings(device_id, 60).sort_values("event_time")
        if df.empty:
            last = self.last_reading(device_id)
            return {"device_id": device_id, "freshness_s": r((utcnow() - last["event_time"]).total_seconds(), 0),
                    "csq": None, "csq_series": [], "queue_len": None, "dropped_total": None, "gps_fix_rate": None,
                    "flags_last_hour": {}, "api_version": __version__, "model_version": self.model.version}
        last = df.iloc[-1]
        return {
            "device_id": device_id, "freshness_s": r((utcnow() - last["event_time"]).total_seconds(), 0),
            "csq": None if pd.isna(last["csq"]) else int(last["csq"]),
            "csq_series": [{"time": t.isoformat(), "csq": None if pd.isna(c) else int(c)} for t, c in zip(df["event_time"], df["csq"])],
            "queue_len": None if pd.isna(last["queue_len"]) else int(last["queue_len"]),
            "dropped_total": None if pd.isna(last["dropped_total"]) else int(last["dropped_total"]),
            "gps_fix_rate": r(df["gps_fix"].mean(), 3),
            "flags_last_hour": {"pms_stall": int((~df["pms_ok"]).sum()), "bme_fail": int((~df["bme_ok"]).sum()),
                                "gas_fault": int((df["gas_fault_mask"].fillna(0) > 0).sum()),
                                "gas_warming": int((~df["gas_warm"]).sum())},
            "api_version": __version__, "model_version": self.model.version,
        }
