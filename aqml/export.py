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

from .features import FEATURES, LOG_FEATURES, split_ranges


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
                   loco: pd.DataFrame, segments_src: Path) -> dict:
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
        # chronological, by target time, cut on whole local days (thesis: 70 / 15 / 15)
        "split_rule": {"train": cfg.train_frac, "val": cfg.val_frac,
                       "test": round(1 - cfg.train_frac - cfg.val_frac, 4)},
        "splits": split_ranges(prep.passes),
        "pi_level": cfg.pi_level,
        "unit_of_prediction": "mean PM2.5 (ug/m3) of one pass over a 250 m road segment",
        # forecasts for target times outside these local hours are extrapolation (no training data)
        "observed_hours_local": [int(np.floor(prep.passes["hour_local"].min())),
                                 int(np.ceil(prep.passes["hour_local"].max()))],
        "features": FEATURES, "log_features": LOG_FEATURES, "corridors": prep.index.corridors,
        "chosen": {str(h): {"model": by_h[h]["chosen"], "params": by_h[h]["params"][by_h[h]["chosen"]],
                            "beats_persistence": by_h[h].get("chosen_beats_persistence"),
                            "test": by_h[h]["test"][by_h[h]["chosen"]],
                            "trained_rows_final": finals[h]["n_rows"]} for h in sorted(finals)},
        "qc": prep.qc_report,
        "candidates": ["Persistence", "SARIMAX", "XGBoost", "SVR", "BSTS", "GPR"],
        "notes": ["Selection per horizon on validation: models that beat persistence on RMSE and MAE, then the "
                  "lowest RMSE. Final models refitted on all splits.",
                  "XGBoost, SVR and GPR predict the ratio to the current 7-day level (robust to seasonal drift).",
                  "SARIMAX and BSTS forecast an hourly city-level series (each pass divided by its segment's typical "
                  "level), scaled back by the target segment's level. BSTS is a structural time-series model "
                  "estimated by maximum likelihood (statsmodels UnobservedComponents), not by MCMC.",
                  f"Intervals: {cfg.pi_level:.0%}. XGBoost and SVR empirical from validation residuals; GPR, "
                  "SARIMAX and BSTS model-based.",
                  "Trained on the device's readings as exported from Supabase (air_quality_readings). The "
                  "readings are used as measured: no calibration was accepted against REMA Gikondo-Mburabuturo "
                  "(calibration/results/calibration.json)."],
    }
    (out / "model_card.json").write_text(json.dumps(_clean(card), indent=2))
    metrics.to_csv(out / "metrics.csv", index=False)
    payload = {"models": metrics.to_dict(orient="records"),
               "leave_one_corridor_out": loco.to_dict(orient="records") if len(loco) else [],
               "xgb_feature_importance": {str(r["horizon_h"]): r.get("xgb_importance", {}) for r in results},
               # test set: confusion matrix and per-class precision / recall / F1, per horizon and model
               "aqi_test": {str(r["horizon_h"]): r.get("aqi", {}) for r in results}}
    (out / "metrics.json").write_text(json.dumps(_clean(payload), indent=2))
    preds = pd.concat([r["predictions"] for r in results], ignore_index=True)
    preds.to_csv(out / "predictions.csv.gz", index=False)
    return card
