"""Data access. SupabaseStore talks to Supabase (PostgREST + Storage) with the SECRET key;
CsvStore keeps everything in memory / local files for development and tests. Both expose the
same methods, so the rest of the API never knows which one it uses."""
from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from aqml.data import BOOL_COLS

PAGE = 1000
READING_COLUMNS = [
    "received_at", "device_id", "fw_version", "boot_id", "seq", "uptime_s", "sampled_at", "time_source",
    "gps_fix", "lat", "lon", "alt_m", "speed_kmh", "sats", "hdop", "pm1", "pm25", "pm10", "pms_frames",
    "pms_ok", "temp_c", "rh_pct", "pressure_hpa", "bme_ok", "co_ppm", "nh3_ppm", "no2_ppm", "so2_ppm",
    "co2_ppm", "co_raw", "nh3_raw", "no2_raw", "so2_raw", "co2_raw", "gas_warm", "gas_fault_mask", "csq",
    "queue_len", "dropped_total",
]


def iso(t) -> str:
    return pd.Timestamp(t).tz_convert("UTC").isoformat() if pd.Timestamp(t).tzinfo else pd.Timestamp(t, tz="UTC").isoformat()


def normalise_readings(df: pd.DataFrame) -> pd.DataFrame:
    """Same dtypes whatever the source: UTC timestamps, boolean flags, numeric values."""
    df = df.copy()
    for c in READING_COLUMNS:
        if c not in df:
            df[c] = np.nan
    for c in ("received_at", "sampled_at"):
        df[c] = pd.to_datetime(df[c], utc=True, format="mixed", errors="coerce")
    for c in BOOL_COLS:
        df[c] = df[c].map(lambda v: str(v).strip().lower() in ("true", "1", "t")).astype(bool)
    return df[READING_COLUMNS]


class SupabaseError(RuntimeError):
    pass


def check(r: httpx.Response):
    """Raise with Supabase's own explanation (e.g. 'Could not find the table ... in the schema cache')."""
    if r.is_error:
        hint = ""
        if r.status_code == 404 and "/rest/v1/" in r.request.url.path:
            hint = (" -> the table is not visible to the API: run supabase/schema.sql in THIS project "
                    "(SQL Editor), then wait a minute or run: notify pgrst, 'reload schema';")
        elif r.status_code in (401, 403):
            hint = " -> wrong key, or permission missing (check .env keys and run supabase/schema.sql)"
        raise SupabaseError(f"Supabase {r.status_code} on {r.request.method} {r.request.url.path}: {r.text[:300]}{hint}")


def clean_json(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if isinstance(v, (float, np.floating)) and not math.isfinite(v):
            v = None
        elif isinstance(v, np.integer):
            v = int(v)
        elif isinstance(v, np.floating):
            v = float(v)
        elif isinstance(v, np.bool_):
            v = bool(v)
        elif isinstance(v, (pd.Timestamp, datetime)):
            v = None if pd.isna(v) else iso(v)      # NaT (e.g. empty sampled_at) -> SQL null, not "NaT"
        out[k] = v
    return out


# ------------------------------------------------------------------------------- Supabase
class SupabaseStore:
    def __init__(self, url: str, key: str, bucket: str = "models", timeout: float = 30):
        if not url or not key:
            raise RuntimeError("SUPABASE_URL and SUPABASE_SECRET_KEY must be set (see .env.example)")
        self.url, self.bucket = url, bucket
        headers = {"apikey": key}
        if key.startswith("eyJ"):                       # legacy JWT keys also go in Authorization
            headers["Authorization"] = f"Bearer {key}"
        self.http = httpx.Client(base_url=url, headers=headers, timeout=timeout)

    # ---- rows ----
    def _select(self, table: str, params: dict, limit: int | None = None) -> list[dict]:
        rows, offset = [], 0
        while True:
            n = PAGE if limit is None else min(PAGE, limit - len(rows))
            r = self.http.get(f"/rest/v1/{table}", params={**params, "limit": n, "offset": offset})
            check(r)
            batch = r.json()
            rows += batch
            offset += len(batch)
            if len(batch) < n or (limit is not None and len(rows) >= limit):
                return rows

    def fetch_readings(self, device_ids, start=None, end=None, limit=None, newest_first=False) -> pd.DataFrame:
        params = {"select": ",".join(READING_COLUMNS), "device_id": f"in.({','.join(device_ids)})",
                  "order": f"received_at.{'desc' if newest_first else 'asc'}"}
        cond = []
        if start is not None:
            cond.append(f"received_at.gte.{iso(start)}")
        if end is not None:
            cond.append(f"received_at.lte.{iso(end)}")
        if cond:
            params["and"] = f"({','.join(cond)})"
        rows = self._select("sensor_readings_v2", params, limit)
        df = normalise_readings(pd.DataFrame(rows, columns=READING_COLUMNS))
        return df.sort_values("received_at").reset_index(drop=True)

    def insert_rows(self, table: str, rows: list[dict], on_conflict: str | None = None, ignore_duplicates=True):
        if not rows:
            return
        prefer = ["return=minimal"] + (["resolution=ignore-duplicates"] if ignore_duplicates else [])
        params = {"on_conflict": on_conflict} if on_conflict else None
        r = self.http.post(f"/rest/v1/{table}", params=params, json=[clean_json(x) for x in rows],
                           headers={"Prefer": ",".join(prefer)})
        check(r)

    def insert_readings(self, rows):
        for i in range(0, len(rows), 500):
            self.insert_rows("sensor_readings_v2", rows[i:i + 500], on_conflict="device_id,boot_id,seq")

    def insert_predictions(self, rows):
        self.insert_rows("air_quality_predictions", rows, on_conflict="device_id,generated_at,horizon_h")

    def fetch_predictions(self, device_id, start, end) -> pd.DataFrame:
        rows = self._select("air_quality_predictions", {
            "select": "*", "device_id": f"eq.{device_id}", "order": "target_time.asc",
            "and": f"(target_time.gte.{iso(start)},target_time.lte.{iso(end)})"})
        df = pd.DataFrame(rows)
        for c in ("generated_at", "target_time"):
            if c in df:
                df[c] = pd.to_datetime(df[c], utc=True, format="mixed")
        return df

    def ping(self) -> bool:
        r = self.http.get("/rest/v1/model_registry", params={"select": "model_version", "limit": 1})
        return r.status_code == 200

    # ---- model registry ----
    def registry_production(self) -> dict | None:
        rows = self._select("model_registry", {"select": "*", "status": "eq.production"}, limit=1)
        return rows[0] if rows else None

    def registry_set_status(self, version: str, status: str):
        r = self.http.patch("/rest/v1/model_registry", params={"model_version": f"eq.{version}"},
                            json={"status": status}, headers={"Prefer": "return=minimal"})
        check(r)

    def registry_insert(self, row: dict):
        self.insert_rows("model_registry", [row], ignore_duplicates=False)

    # ---- storage ----
    def upload_file(self, local: Path, remote: str):
        r = self.http.post(f"/storage/v1/object/{self.bucket}/{remote}", content=Path(local).read_bytes(),
                           headers={"x-upsert": "true", "Content-Type": "application/octet-stream"})
        check(r)

    def download_file(self, remote: str, local: Path):
        r = self.http.get(f"/storage/v1/object/{self.bucket}/{remote}")
        check(r)
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        Path(local).write_bytes(r.content)


# ------------------------------------------------------------------------------- CSV / local
class CsvStore:
    """Local stand-in for Supabase: readings from a CSV (plus anything inserted), predictions in
    memory, registry in a JSON file, storage in a folder."""

    def __init__(self, csv_path: Path | None, state_dir: Path):
        self.state_dir = Path(state_dir)
        (self.state_dir / "storage").mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(csv_path) if csv_path and Path(csv_path).exists() else pd.DataFrame(columns=READING_COLUMNS)
        self.readings = normalise_readings(df)
        self.predictions = pd.DataFrame()
        self.registry_file = self.state_dir / "model_registry.json"

    def fetch_readings(self, device_ids, start=None, end=None, limit=None, newest_first=False) -> pd.DataFrame:
        d = self.readings[self.readings["device_id"].isin(device_ids)]
        if start is not None:
            d = d[d["received_at"] >= pd.Timestamp(start)]
        if end is not None:
            d = d[d["received_at"] <= pd.Timestamp(end)]
        d = d.sort_values("received_at", ascending=not newest_first)
        if limit is not None:
            d = d.head(limit)
        return d.sort_values("received_at").reset_index(drop=True)

    def insert_readings(self, rows):
        new = normalise_readings(pd.DataFrame(rows))
        if new["received_at"].isna().any():
            new.loc[new["received_at"].isna(), "received_at"] = pd.Timestamp.now(tz="UTC")
        both = pd.concat([self.readings, new], ignore_index=True)
        self.readings = both.drop_duplicates(["device_id", "boot_id", "seq"], keep="first").reset_index(drop=True)

    def insert_predictions(self, rows):
        new = pd.DataFrame([clean_json(r) for r in rows])
        for c in ("generated_at", "target_time"):
            new[c] = pd.to_datetime(new[c], utc=True)
        both = pd.concat([self.predictions, new], ignore_index=True)
        self.predictions = both.drop_duplicates(["device_id", "generated_at", "horizon_h"], keep="first")

    def fetch_predictions(self, device_id, start, end) -> pd.DataFrame:
        p = self.predictions
        if p.empty:
            return p
        return p[(p["device_id"] == device_id) & (p["target_time"] >= start) & (p["target_time"] <= end)].sort_values("target_time")

    def ping(self) -> bool:
        return True

    def _registry(self) -> list[dict]:
        return json.loads(self.registry_file.read_text()) if self.registry_file.exists() else []

    def registry_production(self):
        return next((r for r in self._registry() if r["status"] == "production"), None)

    def registry_set_status(self, version, status):
        reg = self._registry()
        for r in reg:
            if r["model_version"] == version:
                r["status"] = status
        self.registry_file.write_text(json.dumps(reg, indent=2, default=str))

    def registry_insert(self, row):
        reg = self._registry()
        if row["status"] == "production" and any(r["status"] == "production" for r in reg):
            raise RuntimeError("a production model already exists")      # mirrors the unique index
        reg.append({**row, "created_at": datetime.now(timezone.utc).isoformat()})
        self.registry_file.write_text(json.dumps(reg, indent=2, default=str))

    def upload_file(self, local, remote):
        dst = self.state_dir / "storage" / remote
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, dst)

    def download_file(self, remote, local):
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.state_dir / "storage" / remote, local)


def make_store(s) -> SupabaseStore | CsvStore:
    if s.data_source == "csv":
        return CsvStore(s.csv_path, s.local_state_dir)
    return SupabaseStore(s.supabase_url, s.supabase_secret_key, s.model_bucket)
