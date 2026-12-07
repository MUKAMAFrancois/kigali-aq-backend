"""Run the whole pipeline: prepare -> train/evaluate every horizon -> leave-one-corridor-out
-> ground-truth checks -> final models -> artifacts.

    python -m aqml.pipeline --data-dir data --out artifacts          # full run
    python -m aqml.pipeline --data-dir data --out artifacts --quick  # 1 h and 24 h, small grids
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from .config import Config
from .evaluate import add_skill
from .export import save_artifacts
from .train import fit_final, leave_one_corridor_out, prepare, run_horizon
from .truth import segment_recovery, sensor_vs_truth


def metrics_table(results: list) -> pd.DataFrame:
    rows = []
    for r in results:
        for split in ("val", "test"):
            for model, m in r[split].items():
                rows.append({"split": split, "horizon_h": r["horizon_h"], "model": model,
                             "chosen": model == r["chosen"], **m})
    return add_skill(pd.DataFrame(rows))


def quick(cfg: Config) -> Config:
    cfg.horizons_h = (1, 24)
    cfg.xgb_grid = cfg.xgb_grid[:2]
    cfg.svr_grid = cfg.svr_grid[:1]
    cfg.sarimax_grid = cfg.sarimax_grid[:1]
    cfg.bsts_grid = cfg.bsts_grid[:1]
    cfg.svr_max_train = 3000
    cfg.gpr_max_train = 300
    cfg.gpr_max_train_loco = 200
    return cfg


def run_all(cfg: Config, log=print, with_loco=True) -> dict:
    t0 = time.time()
    prep = prepare(cfg)
    log(f"Prepared: {prep.qc_report['passes']} passes {prep.qc_report['passes_by_split']} ({time.time() - t0:.0f} s)")
    results = [run_horizon(prep, h, log) for h in cfg.horizons_h]
    metrics = metrics_table(results)
    loco = pd.concat([leave_one_corridor_out(prep, r["horizon_h"], r["chosen"], r["params"][r["chosen"]])
                      for r in results], ignore_index=True) if with_loco else pd.DataFrame()
    truth = {}
    if cfg.truth_segments_file is not None:
        m, truth["segment_effects"] = segment_recovery(prep.passes, pd.read_csv(cfg.truth_segments_file))
    if cfg.truth_file is not None:
        truth["sensor_vs_true"] = sensor_vs_truth(prep.df, pd.read_csv(cfg.truth_file, usecols=["device_id", "datetime", "pm25_true"]))
    finals = {r["horizon_h"]: fit_final(prep, r["horizon_h"], r["chosen"], r["params"][r["chosen"]],
                                        r["interval_q"].get(r["chosen"])) for r in results}
    card = save_artifacts(cfg.out_dir, cfg, prep, results, finals, metrics, loco, truth, cfg.segments_file)
    log(f"Artifacts -> {cfg.out_dir} (model version {card['model_version']}, {time.time() - t0:.0f} s)")
    return {"prep": prep, "results": results, "metrics": metrics, "loco": loco, "truth": truth, "card": card}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir")
    ap.add_argument("--out")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-loco", action="store_true", help="skip leave-one-corridor-out (faster)")
    a = ap.parse_args(argv)
    cfg = Config(data_dir=a.data_dir, out_dir=a.out)
    if a.quick:
        quick(cfg)
    out = run_all(cfg, with_loco=not a.no_loco)
    t = out["metrics"]
    print(t[(t["split"] == "test")].pivot(index="model", columns="horizon_h", values="RMSE").round(2))


if __name__ == "__main__":
    main()
