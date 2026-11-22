"""Save everything the API needs, plus the evaluation results for the thesis."""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import FEATURES, LOG_FEATURES


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def save_bundle(models_dir: Path, h: int, model, imputer, columns):
    """Save one horizon's model. XGBoost boosters are written in XGBoost's own JSON format
    (portable across machines and versions) instead of being pickled; everything else is joblib."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "imputer": imputer, "columns": columns, "horizon_h": h, "xgb_file": None}
    est = getattr(model, "est", None)
    if est is not None and type(est).__name__ == "XGBRegressor":
        xgb_file = f"model_h{h}.xgb.json"
        est.save_model(models_dir / xgb_file)
        bundle["xgb_file"] = xgb_file
        model.est = None                                   # not pickled
        try:
            joblib.dump(bundle, models_dir / f"model_h{h}.joblib", compress=3)
        finally:
            model.est = est
    else:
        joblib.dump(bundle, models_dir / f"model_h{h}.joblib", compress=3)


def model_files(card: dict) -> list[str]:
    """Files belonging to the models listed in a model card (for downloads)."""
    files = []
    for h in card["horizons_h"]:
        files.append(f"models/model_h{h}.joblib")
        if card.get("chosen", {}).get(str(h), {}).get("model") == "XGBoost":
            files.append(f"models/model_h{h}.xgb.json")
    return files


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_artifacts(out: Path, cfg, prep, results: list, finals: dict, metrics: pd.DataFrame,
                   loco: pd.DataFrame, truth: dict | None, segments_src: Path) -> dict:
    out = Path(out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    data_hash = file_sha256(cfg.readings_file)
    version = f"aqml-{datetime.now(timezone.utc):%Y%m%d}-{data_hash[:8]}"
    for h, f in finals.items():
        save_bundle(out / "models", h, f["model"], f["imputer"], f["columns"])
    enc = next(iter(finals.values()))["encodings"].to_json()
    (out / "encodings.json").write_text(json.dumps(_clean(enc)))
    shutil.copy(segments_src, out / "segments.csv")

    by_h = {r["horizon_h"]: r for r in results}
    card = {
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_file": cfg.readings_file.name, "data_sha256": data_hash,
        "device_ids": sorted(prep.df["device_id"].dropna().unique().tolist()),
        "horizons_h": sorted(finals),
        "splits": {"train": f"... to {cfg.train_end}", "val": f"{cfg.val_start} to {cfg.val_end}",
                   "test": f"{cfg.test_start} to {cfg.test_end}"},
        "unit_of_prediction": "mean PM2.5 (ug/m3) of one pass over a 250 m road segment",
        # forecasts for target times outside these local hours are extrapolation (no training data)
        "observed_hours_local": [int(np.floor(prep.passes["hour_local"].min())),
                                 int(np.ceil(prep.passes["hour_local"].max()))],
        "features": FEATURES, "log_features": LOG_FEATURES, "corridors": prep.index.corridors,
        "chosen": {str(h): {"model": by_h[h]["chosen"], "params": by_h[h]["params"][by_h[h]["chosen"]],
                            "test": by_h[h]["test"][by_h[h]["chosen"]],
                            "trained_rows_final": finals[h]["n_rows"]} for h in sorted(finals)},
        "qc": prep.qc_report,
        "notes": ["Model chosen per horizon on validation RMSE; final models refitted on all splits.",
                  "Learned models predict the ratio to the current 7-day level (robust to seasonal drift).",
                  "Random Forest / XGBoost intervals: empirical 90% from validation residuals; GPR: predictive.",
                  "Trained on SYNTHETIC data: performance is not evidence about real Kigali air quality."],
    }
    (out / "model_card.json").write_text(json.dumps(_clean(card), indent=2))
    metrics.to_csv(out / "metrics.csv", index=False)
    payload = {"models": metrics.to_dict(orient="records"),
               "leave_one_corridor_out": loco.to_dict(orient="records") if len(loco) else [],
               "ground_truth_recovery": truth or {},
               "xgb_feature_importance": {str(r["horizon_h"]): r.get("xgb_importance", {}) for r in results}}
    (out / "metrics.json").write_text(json.dumps(_clean(payload), indent=2))
    preds = pd.concat([r["predictions"] for r in results], ignore_index=True)
    preds.to_csv(out / "predictions.csv.gz", index=False)
    return card
