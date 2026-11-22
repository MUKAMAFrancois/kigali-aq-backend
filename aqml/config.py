"""Settings for the ML pipeline: where the data is, splits, horizons, model budgets.

Paths are found automatically:
  * on Kaggle: searches /kaggle/input for sensor_readings_v2.csv and segments.csv,
    and writes to /kaggle/working/artifacts;
  * elsewhere: set AQ_DATA_DIR (or pass data_dir), output goes to ./artifacts.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")


def _find(root: Path, name: str, exclude: tuple[str, ...] = ("fault_test",)) -> Path | None:
    hits = sorted(p for p in root.rglob(name) if not any(x in p.parts for x in exclude))
    return hits[0] if hits else None


@dataclass
class Config:
    data_dir: Path | None = None
    out_dir: Path | None = None
    timezone: str = "Africa/Kigali"
    horizons_h: tuple[int, ...] = (1, 6, 12, 24)
    # chronological splits by the TARGET time (local dates, inclusive)
    train_end: str = "2026-10-10"
    val_start: str = "2026-10-11"
    val_end: str = "2026-10-31"
    test_start: str = "2026-11-01"
    test_end: str = "2026-11-15"
    seed: int = 42
    snap_max_m: float = 150.0          # reading belongs to a segment if within this distance of its centre
    gps_max_hdop: float = 5.0
    gps_max_kmh: float = 80.0          # implied speed between fixes above this = GPS jump
    pm_max: float = 1000.0
    te_smoothing: float = 5.0          # target-encoding pseudo-count (shrinks rare segments to the mean)
    rf_grid: list = field(default_factory=lambda: [
        {"n_estimators": 150, "max_depth": 14, "min_samples_leaf": 5, "max_samples": 0.6},
        {"n_estimators": 150, "max_depth": None, "min_samples_leaf": 10, "max_samples": 0.6},
    ])
    xgb_grid: list = field(default_factory=lambda: [
        {"max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5},
        {"max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5},
        {"max_depth": 6, "learning_rate": 0.03, "subsample": 0.7, "colsample_bytree": 0.7, "min_child_weight": 10},
        {"max_depth": 8, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.6, "min_child_weight": 10},
    ])
    xgb_max_trees: int = 2000
    gpr_max_train: int = 500           # exact GPR is O(n^3): a spread subsample is used
    gpr_max_train_loco: int = 300
    pi_level: float = 0.90

    def __post_init__(self):
        if self.data_dir is None:
            env = os.environ.get("AQ_DATA_DIR")
            self.data_dir = Path(env) if env else (KAGGLE_INPUT if KAGGLE_INPUT.exists() else Path("data"))
        self.data_dir = Path(self.data_dir)
        if self.out_dir is None:
            self.out_dir = (KAGGLE_WORKING if KAGGLE_WORKING.exists() else Path(".")) / "artifacts"
        self.out_dir = Path(self.out_dir)

    # ---- data files ----------------------------------------------------------------------
    def path(self, name: str, required: bool = True) -> Path | None:
        p = _find(self.data_dir, name)
        if p is None and required:
            raise FileNotFoundError(f"{name} not found under {self.data_dir}. On Kaggle, add the dataset "
                                    "as input; elsewhere set AQ_DATA_DIR to the folder holding it.")
        return p

    @property
    def readings_file(self) -> Path:
        return self.path("sensor_readings_v2.csv")

    @property
    def segments_file(self) -> Path:
        return self.path("segments.csv")

    @property
    def truth_segments_file(self) -> Path | None:
        return self.path("ground_truth_segments.csv", required=False)

    @property
    def truth_file(self) -> Path | None:
        return self.path("ground_truth.csv", required=False)
