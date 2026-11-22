"""Upload a air_quality_readings CSV (for example the synthetic dataset) into Supabase.
Rows already present (same device_id, boot_id, seq) are skipped, so it is safe to rerun.

    python -m scripts.load_csv path/to/air_quality_readings.csv
    python -m scripts.load_csv path/to/file.csv --device-id MOBILE_001   # only this device
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.settings import settings                 # noqa: E402
from app.store import READING_COLUMNS, SupabaseStore, normalise_readings   # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--device-id")
    a = ap.parse_args(argv)
    df = normalise_readings(pd.read_csv(a.csv))
    if a.device_id:
        df = df[df["device_id"] == a.device_id]
    store = SupabaseStore(settings.supabase_url, settings.supabase_secret_key)
    rows = df[READING_COLUMNS].to_dict("records")
    for i in range(0, len(rows), 2000):
        store.insert_readings(rows[i:i + 2000])
        print(f"  {min(i + 2000, len(rows)):,} / {len(rows):,}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
