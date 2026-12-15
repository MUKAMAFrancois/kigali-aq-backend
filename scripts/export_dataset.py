"""Download readings from Supabase to CSV.

    python -m scripts.export_dataset                      # study data -> data/air_quality_readings.csv
    python -m scripts.export_dataset --table calibration  # August calibration -> data/calibration_readings.csv
    python -m scripts.export_dataset --table all          # both
    python -m scripts.export_dataset --start 2026-09-01 --end 2026-11-15   # Kigali days, inclusive
    python -m scripts.export_dataset --out ../../ml-pipeline/data

Rows come back exactly as stored (UTC timestamps, the 14 columns), oldest first, in the same
layout `scripts.load_csv` and `aqml.data` read. `--start` / `--end` are Kigali calendar days,
the same cut the migration and the 70/15/15 split use, so a local day is never cut in half.
Without them the whole table is exported. Reads only; it never writes to Supabase.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.settings import settings                       # noqa: E402
from app.store import SupabaseStore                      # noqa: E402
from aqml.data import READING_COLUMNS                    # noqa: E402

TABLES = {"readings": ("air_quality_readings", "air_quality_readings.csv"),
          "calibration": ("calibration_readings", "calibration_readings.csv")}
TZ = "Africa/Kigali"


def kigali_day(text: str) -> pd.Timestamp:
    return pd.Timestamp(text).tz_localize(TZ)


def export(store: SupabaseStore, table: str, out: Path, start=None, end=None) -> int:
    params = {"select": ",".join(READING_COLUMNS), "order": "datetime.asc,device_id.asc"}
    cond = []
    if start:
        cond.append(f"datetime.gte.{kigali_day(start).tz_convert('UTC').isoformat()}")
    if end:                                              # inclusive day: stop before the next one
        cond.append(f"datetime.lt.{(kigali_day(end) + pd.Timedelta(days=1)).tz_convert('UTC').isoformat()}")
    if cond:
        params["and"] = f"({','.join(cond)})"
    rows = store._select(table, params)
    df = pd.DataFrame(rows, columns=READING_COLUMNS)
    if not df.empty:
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.strftime("%Y-%m-%d %H:%M:%S+00")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return len(df)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", choices=[*TABLES, "all"], default="readings")
    ap.add_argument("--start", help="first Kigali day, YYYY-MM-DD")
    ap.add_argument("--end", help="last Kigali day, YYYY-MM-DD (inclusive)")
    ap.add_argument("--out", type=Path, default=ROOT / "data", help="folder for the CSV files (default: data/)")
    a = ap.parse_args(argv)
    store = SupabaseStore(settings.supabase_url, settings.supabase_secret_key)
    for key in (TABLES if a.table == "all" else [a.table]):
        table, name = TABLES[key]
        n = export(store, table, a.out / name, a.start, a.end)
        print(f"{table}: {n:,} rows -> {a.out / name}")


if __name__ == "__main__":
    main()
