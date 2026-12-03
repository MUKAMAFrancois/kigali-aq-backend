"""Live simulator: plays the monitoring device riding one corridor (default C4, Nyamirambo -
Nyarugenge) and sends a reading every 30 s to Supabase, in the firmware v2 format.

Air quality follows Kigali's REMA patterns (monthly level, hour-of-day profile), scaled by each
road segment's typical level from the current model, with traffic spikes and sensor noise.
Readings are inserted with the PUBLISHABLE key (the device's insert-only permission).

    python -m scripts.live_simulator                       # forever, real time, corridor C4
    python -m scripts.live_simulator --backfill-min 70     # first fill the last 70 minutes
    python -m scripts.live_simulator --duration-min 120 --dry-run   # print rows, send nothing
    python -m scripts.live_simulator --csv data/live.csv   # local development without Supabase
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

# REMA Kigali, all stations 2021-2024: mean PM2.5 by month and median by local hour (ug/m3)
REMA_MONTHLY = {1: 51.6, 2: 43.0, 3: 28.2, 4: 23.3, 5: 24.8, 6: 37.2, 7: 47.1, 8: 44.7, 9: 38.7, 10: 29.8, 11: 26.1, 12: 32.4}
REMA_HOURLY = [41, 42, 42, 42, 42, 43, 43, 44, 43, 38, 33, 28, 25, 23, 21, 20, 21, 22, 27, 32, 36, 39, 40, 41]
HOUR_FACTOR = np.array(REMA_HOURLY) / np.mean(REMA_HOURLY)
KIGALI = timezone(timedelta(hours=2))
EARTH_R = 6_371_008.8


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


class Route:
    """The corridor as one polyline, from the road geometry of its 250 m segments."""

    def __init__(self, corridor: str, artifacts: Path):
        geo = json.loads((artifacts / "segments_geo.json").read_text())["segments"]
        segs = sorted((s for s in geo if s["corridor_id"] == corridor), key=lambda s: s["seq"])
        if not segs:
            raise ValueError(f"unknown corridor {corridor}")
        pts, owner = [], []
        for s in segs:
            for p in s["coords"]:
                if not pts or p != pts[-1]:
                    pts.append(p); owner.append(s["segment_id"])
        self.lat, self.lon = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        self.owner = owner
        self.cum = np.concatenate([[0], np.cumsum(haversine(self.lat[:-1], self.lon[:-1], self.lat[1:], self.lon[1:]))])
        self.length = float(self.cum[-1])

    def at(self, d):
        d = float(np.clip(d, 0, self.length))
        i = int(np.clip(np.searchsorted(self.cum, d) - 1, 0, len(self.owner) - 1))
        return float(np.interp(d, self.cum, self.lat)), float(np.interp(d, self.cum, self.lon)), self.owner[i]


class DeviceSimulator:
    def __init__(self, corridor="C4", device_id="DEMO_001", interval_s=30, seed=None, artifacts=ROOT / "artifacts"):
        self.rng = np.random.default_rng(seed)
        self.route = Route(corridor, artifacts)
        enc = json.loads((artifacts / "encodings.json").read_text())
        g = enc["global_mean"]
        self.seg_factor = {k: float(np.clip(v / g, 0.6, 1.8)) for k, v in enc["seg"].items()}
        self.device_id, self.interval, self.corridor = device_id, interval_s, corridor
        self.uptime = 0
        self.pos = float(self.rng.uniform(0, self.route.length))
        self.direction = 1
        self.anom, self.stop_left = 0.0, 0
        # a fixed 5% of this corridor's segments have no usable GSM coverage
        segs = sorted(set(self.route.owner))
        n_dead = max(1, round(0.05 * len(segs)))
        self.dead_zones = set(self.rng.choice(segs, size=n_dead, replace=False).tolist())

    def _grid(self, when: datetime) -> datetime:
        """Snap to the 30 s sampling grid, as the firmware and the database both do."""
        epoch = when.timestamp()
        return datetime.fromtimestamp(math.floor(epoch / 30 + 0.5) * 30, tz=timezone.utc)

    def _move(self, local: datetime):
        h = local.hour + local.minute / 60
        rush = max(math.exp(-0.5 * ((h - 7.5) / 1.0) ** 2), 0.9 * math.exp(-0.5 * ((h - 17.75) / 1.2) ** 2))
        if self.stop_left > 0:
            self.stop_left -= self.interval
            return 0.0, rush
        if self.rng.random() < 0.12:                                      # lights / congestion
            self.stop_left = int(self.rng.uniform(20, 90))
        kmh = max(6.0, 26 * (1 - 0.4 * rush) * self.rng.lognormal(0, 0.15))
        self.pos += self.direction * kmh / 3.6 * self.interval
        if not 0 <= self.pos <= self.route.length:                       # turn round at the corridor ends
            self.pos = float(np.clip(self.pos, 0, self.route.length))
            self.direction *= -1
        return kmh, rush

    def reading(self, when: datetime) -> dict | None:
        """One reading taken at `when` (UTC), or None if the device had no connection.

        Returning None is the point: the device does not buffer, so a sample taken in a
        dead zone is lost and leaves a real hole in the series, exactly as in the
        training data. The dashboard's completeness chart is what shows it.
        """
        self.uptime += self.interval
        local = when.astimezone(KIGALI)
        kmh, rush = self._move(local)
        lat, lon, seg = self.route.at(self.pos)
        h = local.hour + local.minute / 60

        # air: monthly level x hour profile x slow anomaly x road segment x traffic + spikes
        self.anom = 0.995 * self.anom + self.rng.normal(0, 0.25 * math.sqrt(1 - 0.995 ** 2))
        level = REMA_MONTHLY[local.month] * float(np.interp(h, np.arange(24) + 0.5, HOUR_FACTOR, period=24))
        pm25_true = level * math.exp(self.anom) * self.seg_factor.get(seg, 1.0) * (1 + 0.15 * rush)
        if self.rng.random() < 0.04:
            pm25_true += self.rng.lognormal(math.log(20), 0.6)               # exhaust plume
        pm25 = max(1.0, pm25_true * 1.1 * self.rng.lognormal(0, 0.10))     # low-cost sensor reads a little high
        warm = (math.cos(2 * math.pi * (h - 14.5) / 24) + 1) / 2
        temp = 16 + 10 * warm ** 1.3 + self.rng.normal(0, 0.4)
        rh = float(np.clip(85 - 35 * warm + self.rng.normal(0, 3), 25, 98))
        gas_ok = self.uptime >= 600                                          # 10-minute warm-up
        fix = self.rng.random() > 0.01
        e = self.rng.normal(0, 4, 2)                                         # GPS error, metres
        traffic = pm25_true - level

        # No connection -> no row at all. Dead zones belong to a stretch of road, so the
        # same segments go missing on every pass, which is what the field device does.
        if seg in self.dead_zones or self.rng.random() < 0.004:
            return None

        return {
            "device_id": self.device_id,
            "datetime": self._grid(when).isoformat().replace("+00:00", "Z"),
            "corridor": self.corridor,
            "latitude": round(lat + e[1] / 111_320, 6) if fix else None,
            "longitude": round(lon + e[0] / (111_320 * math.cos(math.radians(lat))), 6) if fix else None,
            "pm25": round(pm25, 1),
            "pm10": round(pm25 / self.rng.uniform(0.82, 0.92), 1),
            "so2": round(0.4 + self.rng.normal(0, 0.1), 3) if gas_ok else None,
            "co2": round(425 + 1.2 * max(traffic, 0) + self.rng.normal(0, 10)) if gas_ok else None,
            "co": round(0.3 + 0.03 * max(traffic, 0) + self.rng.normal(0, 0.05), 3) if gas_ok else None,
            "no2": round(0.012 + 0.001 * max(traffic, 0) + abs(self.rng.normal(0, 0.003)), 4) if gas_ok else None,
            "temperature": round(temp, 2),
            "humidity": round(rh, 2),
            "pressure": round(840 + 1.2 * math.cos(2 * math.pi * (h - 10) / 12) + self.rng.normal(0, 0.15), 2),
        }


# ----------------------------------------------------------------------------- sinks
class SupabaseSink:
    def __init__(self, url, key):
        if not url or not key:
            raise SystemExit("Set SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY in .env (or use --dry-run / --csv)")
        # Plain INSERT only: the publishable key may insert but not read, and ON CONFLICT (upsert /
        # ignore-duplicates) needs read access, so RLS rejects it. return=minimal avoids RETURNING.
        headers = {"apikey": key, "Prefer": "return=minimal"}
        if key.startswith("eyJ"):
            headers["Authorization"] = f"Bearer {key}"
        self.http = httpx.Client(base_url=url.rstrip("/"), headers=headers, timeout=20)
        self.queue: list[dict] = []

    def _post(self, rows) -> httpx.Response:
        return self.http.post("/rest/v1/air_quality_readings", json=rows)

    def _post_batch(self, rows):
        """Insert a batch. If it clashes with rows already stored (409, e.g. a retry after a lost
        response), insert one by one and drop the duplicates, which are already in the database."""
        r = self._post(rows)
        if r.status_code != 409:
            r.raise_for_status()
            return
        for row in rows:
            r = self._post([row])
            if r.status_code != 409:
                r.raise_for_status()

    def send(self, rows):
        self.queue += rows
        sent = 0
        try:
            while self.queue:
                # PostgREST needs every object in one request to have the same keys (backfilled rows
                # all have the same keys here, but keep the grouping in case that changes)
                keys = self.queue[0].keys()
                n = 1
                while n < min(len(self.queue), 500) and self.queue[n].keys() == keys:
                    n += 1
                self._post_batch(self.queue[:n])
                sent += n
                self.queue = self.queue[n:]
            return sent
        except httpx.HTTPStatusError as e:              # keep the rows and retry next cycle, like the firmware
            print(f"  upload failed: Supabase {e.response.status_code}: {e.response.text[:200]}; "
                  f"{len(self.queue)} readings queued", flush=True)
            return sent
        except httpx.HTTPError as e:
            print(f"  upload failed ({e}); {len(self.queue)} readings queued", flush=True)
            return sent


class CsvSink:
    def __init__(self, path):
        self.path = Path(path)

    def send(self, rows):
        pd.DataFrame(rows).to_csv(self.path, mode="a", header=not self.path.exists(), index=False)
        return len(rows)


class PrintSink:
    def send(self, rows):
        for r in rows:
            print(json.dumps({k: r[k] for k in ("datetime", "corridor", "latitude", "longitude",
                                                "pm25", "pm10", "temperature", "humidity", "co")}))
        return len(rows)


# def main(argv=None):
#     ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
#     ap.add_argument("--corridor", default=os.getenv("SIM_CORRIDOR", "C4"))
#     ap.add_argument("--device-id", default=os.getenv("DEVICE_ID", "DEMO_001"))
#     ap.add_argument("--interval", type=int, default=30, help="seconds between readings")
#     ap.add_argument("--duration-min", type=float, default=0, help="0 = run until stopped (Ctrl+C)")
#     ap.add_argument("--backfill-min", type=float, default=0, help="first insert readings for the past N minutes")
#     ap.add_argument("--seed", type=int)
#     ap.add_argument("--dry-run", action="store_true", help="print readings, send nothing")
#     ap.add_argument("--csv", help="append to a CSV instead of Supabase (local development)")
#     a = ap.parse_args(argv)
# 
#     sim = DeviceSimulator(a.corridor, a.device_id, a.interval, a.seed)
#     sink = PrintSink() if a.dry_run else CsvSink(a.csv) if a.csv else \
#         SupabaseSink(os.getenv("SUPABASE_URL", ""), os.getenv("SUPABASE_PUBLISHABLE_KEY", ""))
#     print(f"Device {a.device_id} on {a.corridor} ({sim.route.length / 1000:.1f} km), "
#           f"{len(sim.dead_zones)} dead-zone segment(s), every {a.interval} s -> {type(sink).__name__}", flush=True)
# 
#     now = datetime.now(timezone.utc).replace(microsecond=0)
#     if a.backfill_min:
#         n = int(a.backfill_min * 60 // a.interval)
#         rows = [r for k in range(n, 0, -1)
#                 if (r := sim.reading(now - timedelta(seconds=k * a.interval))) is not None]
#         print(f"  backfilled {sink.send(rows)} of {n} readings ({a.backfill_min:.0f} min; "
#               f"the rest fell in a dead zone)", flush=True)
# 
#     end = None if not a.duration_min else time.monotonic() + a.duration_min * 60
#     next_t = time.monotonic()
#     try:
#         while end is None or time.monotonic() < end:
#             row = sim.reading(datetime.now(timezone.utc).replace(microsecond=0))
#             if row is None:                      # no coverage: the sample is simply lost
#                 if not a.dry_run:
#                     print("  (no connection - reading lost, leaving a gap)", flush=True)
#             else:
#                 sent = sink.send([row])
#                 if not a.dry_run:
#                     print(f"  {row['datetime']}  PM2.5 {row['pm25']:6.1f}  "
#                           f"at {row['latitude']},{row['longitude']}  sent {sent}", flush=True)
#             next_t += a.interval
#             time.sleep(max(0.0, next_t - time.monotonic()))
#     except KeyboardInterrupt:
#         print("stopped")
# 
# 
# if __name__ == "__main__":
#     main()


def main(argv=None):
    """Disabled on 2026-12-03, when the real station came online.

    Everything the dashboard shows now comes from the hardware, through Supabase.
    A simulator writing alongside it would put invented readings in the same table
    as measured ones, under a device id of its own — and from there into the
    accuracy figures and, eventually, the thesis. There is no way to tell the two
    apart after the fact, so the runner is closed rather than left to be started by
    habit.

    The classes above are kept, not deleted: `DeviceSimulator` builds the fixtures
    the backend test suite runs on (tests/test_api.py, tests/test_simulator.py), and
    it is the written record of how the demo data was produced, which the methodology
    chapter has to be able to describe.

    To run it again — for a demo with no hardware present — restore the body from
    git history and give it a device id that is clearly not the station.
    """
    raise SystemExit(
        "live_simulator is disabled: the real device airquality-station01 is sending.\n"
        "Readings now come from the hardware only. See the docstring in this file."
    )


if __name__ == "__main__":
    main()
