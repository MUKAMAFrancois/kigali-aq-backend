"""Settings for the ML pipeline: where the data is, splits, horizons, model budgets.

Paths are found automatically:
  * on Kaggle: searches /kaggle/input for air_quality_readings.csv and segments.csv,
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
    # Chronological split by the TARGET time (thesis: 70 / 15 / 15), cut on whole local days.
    # The test share is whatever is left after these two.
    train_frac: float = 0.70
    val_frac: float = 0.15
    seed: int = 42
    snap_max_m: float = 150.0          # reading belongs to a segment if within this distance of its centre
    gps_max_kmh: float = 80.0          # implied speed between fixes above this = GPS jump
    te_smoothing: float = 5.0          # target-encoding pseudo-count (shrinks rare segments to the mean)

    # ---- quality control ----------------------------------------------------------------
    # The device reports measurements only -- no sensor flags, no device-status columns --
    # so validity is decided from the values. These bounds are published in
    # model_card.json["qc"]["thresholds"] so the numbers in the report can be checked
    # without reading the code.
    ranges: dict = field(default_factory=lambda: {
        "pm25":        (0.0, 1000.0),    # exclusive low: a stalled PMS reports 0
        "pm10":        (0.0, 2000.0),
        "temperature": (0.0, 50.0),      # Kigali 10-30 C plus enclosure heating; rails sit far outside
        "humidity":    (5.0, 100.0),     # a BME reading exactly 0 is a failure, not dry air
        "pressure":    (800.0, 880.0),   # ~840 hPa at 1550 m, NOT sea-level 1013: the sharpest
                                         # test of a failed BME280 we have left
        "co":          (0.0, 50.0),
        "no2":         (0.0, 0.5),
        "so2":         (0.0, 1.0),       # carries the uncalibrated module's ~+0.4 ppm offset
        "co2":         (350.0, 5000.0),  # outdoor baseline ~420; below 350 outdoors is a fault
    })
    pm_ratio_tol: float = 1.05         # PM2.5 above PM10 by more than this is inverted
    pm_stuck_n: int = 20               # 20 x 30 s = 10 min of identical PM2.5 means a frozen sensor
    gps_stuck_n: int = 40              # 40 x 30 s = 20 min of an identical position
    gps_bbox_margin_deg: float = 0.05  # ~5.5 km around the study corridors
    # A pass covers a 250 m segment in one to three readings, so a two-sample hole is most
    # of a pass: break at 90 s, which tolerates one missing sample and breaks on two.
    gap_break_s: float = 90.0
    # Matches the longest modelled outage: longer than this counts as "not collecting"
    # (transit, a break, overnight) rather than as lost data.
    idle_break_s: float = 1800.0
    # ---- candidate models (thesis): SARIMAX, XGBoost, SVR, BSTS, GPR vs persistence ----------
    svr_grid: list = field(default_factory=lambda: [
        {"C": 1.0, "epsilon": 0.05, "gamma": "scale"},
        {"C": 3.0, "epsilon": 0.05, "gamma": "scale"},
        {"C": 10.0, "epsilon": 0.1, "gamma": "scale"},
    ])
    svr_max_train: int = 6000          # kernel SVR is O(n^2) in memory: a spread subsample above this
    # SARIMAX on the hourly city-level series: (p, d, q) x (P, D, Q, 24). Exogenous terms are
    # the calendar flags known in advance (weekend, rush hour), so a forecast never needs a
    # weather forecast it does not have.
    sarimax_grid: list = field(default_factory=lambda: [
        {"order": [1, 0, 0], "seasonal_order": [1, 0, 0, 24]},
        {"order": [1, 0, 1], "seasonal_order": [1, 0, 1, 24]},
        {"order": [2, 0, 1], "seasonal_order": [1, 0, 1, 24]},
    ])
    # Structural time series (the BSTS candidate): local level (+ optional slope) and a daily
    # cycle as a few harmonics, plus the same calendar regressors.
    bsts_grid: list = field(default_factory=lambda: [
        {"level": "local level", "harmonics": 3},
        {"level": "local level", "harmonics": 6},
        {"level": "local linear trend", "harmonics": 3},
    ])
    ts_maxiter: int = 200
    xgb_grid: list = field(default_factory=lambda: [
        {"max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5},
        {"max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5},
        {"max_depth": 6, "learning_rate": 0.03, "subsample": 0.7, "colsample_bytree": 0.7, "min_child_weight": 10},
        {"max_depth": 8, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.6, "min_child_weight": 10},
    ])
    xgb_max_trees: int = 2000
    gpr_max_train: int = 500           # exact GPR is O(n^3): a spread subsample is used
    gpr_max_train_loco: int = 300
    pi_level: float = 0.95             # thesis: 95% prediction intervals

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
        return self.path("air_quality_readings.csv")

    @property
    def segments_file(self) -> Path:
        return self.path("segments.csv")

    @property
    def truth_segments_file(self) -> Path | None:
        return self.path("ground_truth_segments.csv", required=False)

    @property
    def truth_file(self) -> Path | None:
        return self.path("ground_truth.csv", required=False)
