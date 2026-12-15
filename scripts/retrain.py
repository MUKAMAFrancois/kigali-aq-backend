"""Weekly retraining (run by GitHub Actions; can also be run by hand).

    python -m scripts.retrain                 # full run: train, compare, upload, register
    python -m scripts.retrain --dry-run       # train and compare only; nothing uploaded
    python -m scripts.retrain --quick         # small search grids (faster)

Steps
  1. cutoff = now - LAG days (default 3): late uploads and 24 h targets have arrived by then,
     or the end of the study window if that is earlier (RETRAIN_START / RETRAIN_END)
  2. load every reading of the training devices (TRAIN_DEVICE_IDS) from the window's start up to
     the cutoff. The study window is 1 Sept - 15 Nov 2026 (Kigali): August is the calibration
     period and lives in its own table, and rows after 15 Nov are not part of the study
  3. split by time, chronologically: 70 / 15 / 15 of the passes (thesis), cut on whole days
  4. full retraining from scratch with the aqml pipeline; model chosen per horizon on validation
     (beat persistence on RMSE and MAE, then the lowest RMSE)
  5. champion (current production model) vs challenger, both scored on the test passes that
     came *after* the champion's own training data ended -- the only ones neither has seen.
     With fewer than MIN_NEW_PASSES of those there is nothing fair to compare on, and the
     champion stays: retraining on the same data must not swap models by chance.
  6. promote if the challenger's mean RMSE is not worse and no horizon is >10% worse
  7. upload the files to the 'models' bucket and record the run in model_registry
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqml.config import Config                                    # noqa: E402
from aqml.features import build_features, split_ranges           # noqa: E402
from aqml.pipeline import metrics_table, quick as quick_cfg      # noqa: E402
from aqml.export import save_artifacts, file_sha256              # noqa: E402
from aqml.train import fit_final, prepare, run_horizon           # noqa: E402
from app.model_store import download_version                     # noqa: E402
from app.settings import settings                                # noqa: E402
from app.store import make_store                                 # noqa: E402
from aqml.predict import Forecaster, ready                       # noqa: E402

TZ = "Africa/Kigali"
MIN_NEW_PASSES = 50


def unseen_test(prep, after) -> pd.DataFrame:
    """Test passes later than `after` (the champion's data_end): unseen by both models."""
    P = prep.passes[prep.passes["split"] == "test"]
    return P if after is None else P[P["time"] > pd.Timestamp(after)]


def challenger_rmse(results, after) -> dict:
    out = {}
    for r in results:
        d = r["predictions"]
        d = d[(d["split"] == "test") & (d["model"] == r["chosen"])]
        if after is not None:
            d = d[d["time"] > pd.Timestamp(after)]
        if len(d):
            out[r["horizon_h"]] = float(np.sqrt(np.mean((d["pred"] - d["y"]) ** 2)))
    return out


def champion_rmse(prep, champ: Forecaster, horizons, after=None) -> dict:
    """RMSE of the production model on this run's unseen test passes, per horizon."""
    P = unseen_test(prep, after)
    out = {}
    for h in horizons:
        if int(h) not in champ.models:
            continue
        X = build_features(prep.ctx, champ.encodings, prep.index, target_utc=P["time"],
                           cutoff_utc=P["time"] - pd.Timedelta(hours=int(h)), segment_ids=P["segment_id"].to_numpy(), tz=TZ)
        keep = X.attrs["has_history"]
        X, y = X[keep].reset_index(drop=True), P["pm25"].to_numpy()[keep]
        b = champ.models[int(h)]
        p, _, _ = ready(b["model"], prep.ctx, champ.encodings).predict(X, b["imputer"].transform(X, b["columns"]))
        out[int(h)] = float(np.sqrt(np.mean((p - y) ** 2)))
    return out


def decide(challenger: dict, champion: dict | None, tolerance=0.10) -> tuple[bool, str]:
    if not champion:
        return True, "no production model yet"
    common = [h for h in challenger if h in champion]
    mc, mp = np.mean([challenger[h] for h in common]), np.mean([champion[h] for h in common])
    worse = [h for h in common if challenger[h] > champion[h] * (1 + tolerance)]
    if mc > mp:
        return False, f"mean test RMSE {mc:.2f} is worse than production's {mp:.2f}"
    if worse:
        return False, f"more than {tolerance:.0%} worse than production at {worse} h"
    return True, f"mean test RMSE {mc:.2f} vs production {mp:.2f}"


def git_sha() -> str | None:
    if os.getenv("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip() or None
    except Exception:
        return None


def summary_md(row, chal, champ, splits) -> str:
    lines = [f"## Retraining {row['model_version']}", "",
             f"- Data: {row['n_readings']:,} readings, {row['n_passes']:,} passes, up to {row['data_end']}",
             "- Splits (70 / 15 / 15): " + " · ".join(f"{k} {v['from']} to {v['to']} ({v['passes']:,} passes)"
                                                    for k, v in splits.items() if v),
             f"- **Decision: {row['status']}** ({row['decision']})", "",
             "| Horizon | New model | Test RMSE | Production RMSE |", "|---|---|---|---|"]
    for h, v in chal.items():
        lines.append(f"| {h} h | {v['model']} | {v['rmse']:.2f} | {champ.get(h, float('nan')):.2f} |")
    lines += ["", "RMSE on the test passes neither model was trained on."]
    return "\n".join(lines)


def window(now, lag_days, start=None, end=None):
    """(start, cutoff) in UTC. `start`/`end` are Kigali days, `end` inclusive; the cutoff is the
    earlier of now - lag and the end of `end` (one second before the next local midnight)."""
    cutoff = now - pd.Timedelta(days=lag_days)
    if end:
        cutoff = min(cutoff, (pd.Timestamp(end, tz=TZ) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)).tz_convert("UTC"))
    return (pd.Timestamp(start, tz=TZ).tz_convert("UTC") if start else None), cutoff


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lag-days", type=float, default=float(os.getenv("RETRAIN_LAG_DAYS", "3")))
    ap.add_argument("--now", help="pretend the run happens at this UTC time (for testing)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-passes", type=int, default=int(os.getenv("RETRAIN_MIN_PASSES", "300")))
    ap.add_argument("--min-days", type=int, default=int(os.getenv("RETRAIN_MIN_DAYS", "21")),
                    help="days of data needed in all; split 70/15/15 (21 -> test of at least 3 days)")
    ap.add_argument("--horizons", help="comma-separated subset, e.g. 1,24 (default: 1,6,12,24)")
    ap.add_argument("--start", default=os.getenv("RETRAIN_START") or None,
                    help="first Kigali day of training data, e.g. 2026-09-01 (default: all)")
    ap.add_argument("--end", default=os.getenv("RETRAIN_END") or None,
                    help="last Kigali day of training data, inclusive, e.g. 2026-11-15 (default: none)")
    a = ap.parse_args(argv)

    store = make_store(settings)
    now = pd.Timestamp(a.now, tz="UTC") if a.now else pd.Timestamp(datetime.now(timezone.utc))
    start, cutoff = window(now, a.lag_days, a.start, a.end)
    version = f"aqml-{now:%Y%m%d-%H%M}"
    since = f"from {start:%Y-%m-%d %H:%M} " if start is not None else ""
    print(f"Retraining {version}: data {since}up to {cutoff:%Y-%m-%d %H:%M} UTC from {settings.train_device_ids}", flush=True)

    raw = store.fetch_readings(settings.train_device_ids, start=start, end=cutoff)
    if raw.empty:
        print("No training data: nothing to do."); return 0
    work = Path(tempfile.mkdtemp(prefix="aq-retrain-"))
    data_dir, out_dir = work / "data", work / "artifacts"
    data_dir.mkdir()
    raw.to_csv(data_dir / "air_quality_readings.csv", index=False)             # snapshot of the training data
    shutil.copy(settings.local_artifacts / "segments.csv", data_dir / "segments.csv")

    cfg = Config(data_dir=data_dir, out_dir=out_dir)
    if a.quick:
        quick_cfg(cfg)
    cfg.horizons_h = tuple(int(h) for h in a.horizons.split(",")) if a.horizons else (1, 6, 12, 24)
    prep = prepare(cfg)
    splits = split_ranges(prep.passes)
    counts = prep.passes["split"].value_counts().to_dict()
    print(f"Passes per split: {counts}", flush=True)
    needed = {"train": a.min_passes, "val": a.min_passes // 6, "test": a.min_passes // 6}
    short = {k: counts.get(k, 0) for k, n in needed.items() if counts.get(k, 0) < n}
    # a 70/15/15 split of a few days would still have passes in every set, but the test period
    # would be a day or two: too short to judge a model on. Each set needs whole days too.
    need_days = {"train": round(0.70 * a.min_days), "val": max(1, round(0.15 * a.min_days)),
                 "test": max(1, round(0.15 * a.min_days))}
    short.update({f"{k}_days": (splits.get(k) or {}).get("days", 0) for k, n in need_days.items()
                  if (splits.get(k) or {}).get("days", 0) < n})
    if short:
        print(f"Not enough data for a fair retraining ({short} < {needed} passes, {need_days} days); production model kept."); return 0

    results = [run_horizon(prep, h) for h in cfg.horizons_h]
    metrics = metrics_table(results)
    finals = {r["horizon_h"]: fit_final(prep, r["horizon_h"], r["chosen"], r["params"][r["chosen"]],
                                        r["interval_q"].get(r["chosen"])) for r in results}
    save_artifacts(out_dir, cfg, prep, results, finals, metrics, pd.DataFrame(), data_dir / "segments.csv")
    card = json.loads((out_dir / "model_card.json").read_text())
    card["model_version"] = version
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=2))
    chal = {r["horizon_h"]: {"model": r["chosen"], "rmse": r["test"][r["chosen"]]["RMSE"]} for r in results}

    champ_rmse, champ_version, after, why = {}, None, None, None
    prod = store.registry_production()
    if prod:
        after = prod.get("data_end")
        n_new = len(unseen_test(prep, after))
        if n_new < MIN_NEW_PASSES:
            champ_version = prod["model_version"]
            promote, why = False, (f"only {n_new} test passes after production's data ended ({after}); "
                                   "nothing fair to compare on, production kept")
        else:
            try:
                path = download_version(store, prod["storage_path"], [r["horizon_h"] for r in results], work / "champion")
                champ_rmse = champion_rmse(prep, Forecaster.load(path), cfg.horizons_h, after)
                champ_version = prod["model_version"]
            except Exception as e:
                print(f"Could not score the production model ({e}); comparing without it.")
    if why is None:
        if champ_rmse:                      # both scored on the same unseen passes
            for h, v in challenger_rmse(results, after).items():
                chal[h]["rmse"] = v
        promote, why = decide({h: v["rmse"] for h, v in chal.items()}, champ_rmse or None)

    row = {"model_version": version, "status": "production" if promote else "rejected",
           "data_start": prep.df["event_time"].min().isoformat(), "data_end": cutoff.isoformat(),
           "n_readings": int(len(raw)), "n_passes": int(len(prep.passes)), "storage_path": version,
           "metrics": {"horizons_h": list(cfg.horizons_h), "challenger": {str(h): v for h, v in chal.items()},
                       "champion": {str(h): v for h, v in champ_rmse.items()}, "champion_version": champ_version,
                       "splits": splits, "data_sha256": file_sha256(data_dir / "air_quality_readings.csv")},
           "decision": why, "git_sha": git_sha()}
    md = summary_md(row, chal, champ_rmse, splits)
    print("\n" + md + "\n", flush=True)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(md)
    if a.dry_run:
        print(f"Dry run: artifacts left in {out_dir}; nothing uploaded."); return 0

    for f in sorted(out_dir.rglob("*")):
        if f.is_file() and f.suffix != ".gz":
            store.upload_file(f, f"{version}/{f.relative_to(out_dir).as_posix()}")
    if promote and prod:
        store.registry_set_status(prod["model_version"], "archived")
    store.registry_insert(row)
    print(f"Registered {version} as {row['status']}.")
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
