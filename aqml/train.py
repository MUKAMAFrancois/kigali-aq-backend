"""Training and model selection.

Per horizon:
  A. fit on train, tune and compare on validation (model selection uses validation only);
  B. refit the tuned models on train + validation, evaluate once on test;
  C. leave-one-corridor-out: refit without one corridor, test on that corridor (unseen roads);
  D. final model for deployment: chosen model refitted on all data.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .data import load_readings, load_segments
from .evaluate import regression_metrics
from .features import (Context, Imputer, build_features, build_passes, feature_columns, fit_encodings,
                       split_passes)
from .geo import SegmentIndex, snap_readings
from .models import Baseline, level, make_gpr, make_rf, make_xgb, spread_subsample
from .qc import run_qc

LEARNED = ["Random Forest", "XGBoost", "GPR"]


@dataclass
class Prepared:
    cfg: Config
    df: pd.DataFrame
    passes: pd.DataFrame
    index: SegmentIndex
    qc_report: dict
    ctx: Context = field(repr=False, default=None)


def prepare(cfg: Config, readings: pd.DataFrame | None = None) -> Prepared:
    raw = readings if readings is not None else load_readings(cfg.readings_file)
    index = SegmentIndex(load_segments(cfg.segments_file))
    df, rep = run_qc(raw, cfg, bbox=index.bbox(cfg.gps_bbox_margin_deg))
    df = snap_readings(df, index, cfg.snap_max_m)
    rep["on_route_rows"] = int((df["pm_valid"] & df["on_route"]).sum())
    passes = build_passes(df, cfg.timezone, cfg.gap_break_s)
    passes["split"] = split_passes(passes, cfg)
    rep["passes"] = int(len(passes))
    rep["passes_by_split"] = passes["split"].value_counts().to_dict()
    return Prepared(cfg, df, passes, index, rep, Context(df, passes))


@dataclass
class Examples:
    Xf: pd.DataFrame
    yf: np.ndarray
    Mf: np.ndarray
    Xe: pd.DataFrame
    ye: np.ndarray
    Me: np.ndarray
    meta_e: pd.DataFrame
    enc: object
    imputer: Imputer
    cols: list


def _examples(prep: Prepared, p: pd.DataFrame, h: int, enc, loo: bool, ctx: Context):
    X = build_features(ctx, enc, prep.index, target_utc=p["time"], cutoff_utc=p["time"] - pd.Timedelta(hours=h),
                       segment_ids=p["segment_id"].to_numpy(),
                       dates_for_loo=p["date_local"].to_numpy() if loo else None, tz=prep.cfg.timezone)
    keep = X.attrs["has_history"]
    meta = p.loc[:, ["segment_id", "corridor_id", "time", "date_local"]].reset_index(drop=True)
    return X[keep].reset_index(drop=True), p["pm25"].to_numpy()[keep], meta[keep].reset_index(drop=True)


def make_examples(prep: Prepared, h: int, fit_splits, eval_split, exclude_corridor=None) -> Examples:
    P = prep.passes
    fit_p = P[P["split"].isin(fit_splits)]
    eval_p = P[P["split"] == eval_split]
    ctx = prep.ctx
    if exclude_corridor is not None:                      # the corridor is "never driven" for fitting
        fit_p = fit_p[fit_p["corridor_id"] != exclude_corridor]
        eval_p = eval_p[eval_p["corridor_id"] == exclude_corridor]
        ctx = Context(prep.df, P[P["corridor_id"] != exclude_corridor])
    enc = fit_encodings(fit_p, prep.cfg.te_smoothing)
    Xf, yf, _ = _examples(prep, fit_p, h, enc, True, ctx)
    Xe, ye, meta = _examples(prep, eval_p, h, enc, False, ctx)
    cols = feature_columns(prep.index)
    imp = Imputer.fit(Xf[cols])
    return Examples(Xf, yf, imp.transform(Xf, cols), Xe, ye, imp.transform(Xe, cols), meta, enc, imp, cols)


def _baselines():
    return [Baseline("Persistence", "last_value"), Baseline("Segment-hour average", "seghour_te")]


def _fit_learned(name, params, ex: Examples, cfg: Config, n_trees=None, early=False, gpr_n=None):
    base = level(ex.Xf)
    if name == "Random Forest":
        m = make_rf(params, cfg.seed).fit(ex.Mf, ex.yf, base)
    elif name == "XGBoost":
        if early:
            m = make_xgb(params, cfg.seed, cfg.xgb_max_trees, early_stop=100)
            m.fit(ex.Mf, ex.yf, base, eval_set=[(ex.Me, ex.ye, level(ex.Xe))], verbose=False)
        else:
            m = make_xgb(params, cfg.seed, n_trees).fit(ex.Mf, ex.yf, base, verbose=False)
    else:
        m = make_gpr(ex.Mf.shape[1], cfg.seed, max_rows=gpr_n or cfg.gpr_max_train)
        m.fit(ex.Mf, ex.yf, base)
    return m


def _rows(split, h, name, ex: Examples, pred, lo, hi):
    d = ex.meta_e.copy()
    d["split"], d["horizon_h"], d["model"] = split, h, name
    d["y"], d["pred"] = ex.ye, pred
    d["lo"], d["hi"] = lo if lo is not None else np.nan, hi if hi is not None else np.nan
    d["last_age_min"] = ex.Xe["last_age_min"].to_numpy()
    return d


def run_horizon(prep: Prepared, h: int, log=print) -> dict:
    cfg, t0 = prep.cfg, time.time()
    out = {"horizon_h": h, "params": {}, "val": {}, "test": {}, "interval_q": {}}
    preds = []

    # ---- A. validation: tune ------------------------------------------------------------
    ex = make_examples(prep, h, ["train"], "val")
    out["n_train"], out["n_val"] = len(ex.yf), len(ex.ye)
    for b in _baselines():
        p, _, _ = b.predict(ex.Xe)
        out["val"][b.name] = regression_metrics(ex.ye, p)
        preds.append(_rows("val", h, b.name, ex, p, None, None))
    candidates = {"Random Forest": cfg.rf_grid, "XGBoost": cfg.xgb_grid, "GPR": [{}]}
    fitted = {}
    for name, grid in candidates.items():
        best = None
        for params in grid:
            m = _fit_learned(name, params, ex, cfg, early=True)
            p, lo, hi = m.predict(ex.Xe, ex.Me)
            rmse = regression_metrics(ex.ye, p)["RMSE"]
            if best is None or rmse < best[0]:
                best = (rmse, params, m)
        rmse, params, m = best
        m.calibrate_interval(ex.Xe, ex.Me, ex.ye, cfg.pi_level)
        if name == "XGBoost":
            params = {**params, "n_trees": int(m.est.best_iteration) + 1}
        out["params"][name], out["interval_q"][name] = params, m.interval_q
        p, lo, hi = m.predict(ex.Xe, ex.Me)
        out["val"][name] = regression_metrics(ex.ye, p, lo, hi)
        preds.append(_rows("val", h, name, ex, p, lo, hi))
        fitted[name] = m
    chosen = min(LEARNED, key=lambda n: out["val"][n]["RMSE"])
    out["chosen"] = chosen
    log(f"  h={h:>2}: validation RMSE " + ", ".join(f"{n} {out['val'][n]['RMSE']:.2f}" for n in out["val"])
        + f" -> chosen {chosen}")

    # ---- B. test: refit on train + validation, evaluate once ------------------------------
    ex = make_examples(prep, h, ["train", "val"], "test")
    out["n_test"] = len(ex.ye)
    for b in _baselines():
        p, _, _ = b.predict(ex.Xe)
        out["test"][b.name] = regression_metrics(ex.ye, p)
        preds.append(_rows("test", h, b.name, ex, p, None, None))
    for name in LEARNED:
        params = dict(out["params"][name])
        n_trees = params.pop("n_trees", None)
        m = _fit_learned(name, params, ex, cfg, n_trees=n_trees)
        m.interval_q = out["interval_q"][name]
        p, lo, hi = m.predict(ex.Xe, ex.Me)
        out["test"][name] = regression_metrics(ex.ye, p, lo, hi)
        preds.append(_rows("test", h, name, ex, p, lo, hi))
        if name == "XGBoost":
            imp = pd.Series(m.est.feature_importances_, index=ex.cols).sort_values(ascending=False)
            out["xgb_importance"] = imp.round(4).to_dict()
    out["predictions"] = pd.concat(preds, ignore_index=True)
    log(f"        test RMSE " + ", ".join(f"{n} {out['test'][n]['RMSE']:.2f}" for n in out["test"])
        + f"  ({time.time() - t0:.0f} s)")
    return out


def leave_one_corridor_out(prep: Prepared, h: int, name: str, params: dict) -> pd.DataFrame:
    """Accuracy on roads the model has never seen: for each corridor, fit without it, test on it."""
    cfg = prep.cfg
    params = dict(params)
    n_trees = params.pop("n_trees", None)
    rows = []
    for k in prep.index.corridors:
        ex = make_examples(prep, h, ["train", "val"], "test", exclude_corridor=k)
        if len(ex.ye) == 0:
            continue
        m = _fit_learned(name, params, ex, cfg, n_trees=n_trees, gpr_n=cfg.gpr_max_train_loco)
        p, _, _ = m.predict(ex.Xe, ex.Me)
        r = regression_metrics(ex.ye, p)
        pers = regression_metrics(ex.ye, _baselines()[0].predict(ex.Xe)[0])
        rows.append({"horizon_h": h, "corridor_left_out": k, "model": name, "n": r["n"], "MAE": r["MAE"],
                     "RMSE": r["RMSE"], "bias": r["bias"], "persistence_RMSE": pers["RMSE"]})
    return pd.DataFrame(rows)


def fit_final(prep: Prepared, h: int, name: str, params: dict, interval_q) -> dict:
    """Deployment model: chosen model and settings, refitted on all splits."""
    cfg = prep.cfg
    P = prep.passes
    allp = P[P["split"] != "none"]
    enc = fit_encodings(allp, cfg.te_smoothing)
    X, y, _ = _examples(prep, allp, h, enc, True, prep.ctx)
    cols = feature_columns(prep.index)
    imp = Imputer.fit(X[cols])
    ex = Examples(X, y, imp.transform(X, cols), X.iloc[:0], np.array([]), np.empty((0, len(cols))),
                  pd.DataFrame(), enc, imp, cols)
    params = dict(params)
    n_trees = params.pop("n_trees", None)
    m = _fit_learned(name, params, ex, cfg, n_trees=n_trees)
    m.interval_q = interval_q
    return {"model": m, "encodings": enc, "imputer": imp, "columns": cols, "n_rows": int(len(y))}
