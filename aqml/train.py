"""Training and model selection.

Candidates (thesis Ch. 3): SARIMAX, XGBoost, SVR, BSTS and GPR, against a persistence baseline.

Per horizon:
  A. fit on train, tune each model on validation; select (thesis selection order): the models
     that beat persistence on validation RMSE *and* MAE, then the lowest validation RMSE;
  B. refit the tuned models on train + validation, evaluate once on test;
  C. leave-one-corridor-out: refit without one corridor, test on that corridor (unseen roads);
  D. final model for deployment: chosen model refitted on all data.

For the report: every tuning candidate's validation score is kept (`tuning`), XGBoost's
test-set SHAP values are summarised (`xgb_shap`), walk_forward() re-scores the tuned models
from several rolling origins inside train + validation, and ts_results() refits a time-series
model to read its coefficients and components.

The split is chronological, 70 / 15 / 15 of the passes by target time (features.split_passes).
The two time-series models do not depend on the horizon, so each is fitted once per training
period and reused for all four horizons.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .data import load_readings, load_segments
from .evaluate import BASELINE, aqi_report, beats_baseline, regression_metrics
from .features import (Context, Imputer, build_features, build_passes, feature_columns, fit_encodings,
                       split_passes)
from .geo import SegmentIndex, snap_readings
from .models import Baseline, hourly_series, level, make_gpr, make_svr, make_ts, make_xgb, xgb
from .qc import run_qc

MODELS = ["SARIMAX", "XGBoost", "SVR", "BSTS", "GPR"]
TS_MODELS = {"SARIMAX", "BSTS"}


@dataclass
class Prepared:
    cfg: Config
    df: pd.DataFrame
    passes: pd.DataFrame
    index: SegmentIndex
    qc_report: dict
    ctx: Context = field(repr=False, default=None)
    ts_cache: dict = field(repr=False, default_factory=dict)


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
    fit_p: pd.DataFrame = None          # passes the models are fitted on
    ctx: Context = None                 # what is known: the time-series models filter its passes
    key: tuple = ()                     # identifies the fitting data, for the time-series cache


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
    return Examples(Xf, yf, imp.transform(Xf, cols), Xe, ye, imp.transform(Xe, cols), meta, enc, imp, cols,
                    fit_p, ctx, (tuple(sorted(fit_splits)), exclude_corridor))


def _fit(name, params, ex: Examples, prep: Prepared, n_trees=None, early=False, gpr_n=None):
    """Fit one candidate. Time-series fits are cached per fitting period, since they do not
    depend on the horizon; they are then bound to the context's passes for forecasting."""
    cfg = prep.cfg
    if name in TS_MODELS:
        key = (name, json.dumps(params, sort_keys=True), ex.key)
        m = prep.ts_cache.get(key)
        if m is None:
            m = make_ts(name, params, cfg.timezone, cfg.ts_maxiter).fit(ex.fit_p, ex.enc)
            prep.ts_cache[key] = m
        return m.bind(ex.ctx.passes, ex.enc)
    base = level(ex.Xf)
    if name == "XGBoost":
        if early:
            m = make_xgb(params, cfg.seed, cfg.xgb_max_trees, early_stop=100)
            return m.fit(ex.Mf, ex.yf, base, eval_set=[(ex.Me, ex.ye, level(ex.Xe))], verbose=False)
        return make_xgb(params, cfg.seed, n_trees).fit(ex.Mf, ex.yf, base, verbose=False)
    if name == "SVR":
        return make_svr(params, cfg.svr_max_train).fit(ex.Mf, ex.yf, base)
    return make_gpr(ex.Mf.shape[1], cfg.seed, max_rows=gpr_n or cfg.gpr_max_train).fit(ex.Mf, ex.yf, base)


def _grids(cfg: Config) -> dict:
    return {"SARIMAX": cfg.sarimax_grid, "XGBoost": cfg.xgb_grid, "SVR": cfg.svr_grid,
            "BSTS": cfg.bsts_grid, "GPR": [{}]}


def _rows(split, h, name, ex: Examples, pred, lo, hi):
    d = ex.meta_e.copy()
    d["split"], d["horizon_h"], d["model"] = split, h, name
    d["y"], d["pred"] = ex.ye, pred
    d["lo"], d["hi"] = lo if lo is not None else np.nan, hi if hi is not None else np.nan
    d["last_age_min"] = ex.Xe["last_age_min"].to_numpy()
    return d


def select(val: dict) -> tuple[str, bool]:
    """Thesis selection order: beat persistence on RMSE and MAE, then the lowest RMSE. If no
    model beats persistence the lowest RMSE is still deployed, and the flag says so."""
    ok = [n for n in MODELS if n in val and beats_baseline(val[n], val[BASELINE])]
    pool = ok or [n for n in MODELS if n in val]
    return min(pool, key=lambda n: val[n]["RMSE"]), bool(ok)


def run_horizon(prep: Prepared, h: int, log=print) -> dict:
    cfg, t0 = prep.cfg, time.time()
    out = {"horizon_h": h, "params": {}, "val": {}, "test": {}, "interval_q": {}, "aqi": {}, "tuning": []}
    preds = []
    persistence = Baseline()

    # ---- A. validation: tune ------------------------------------------------------------
    ex = make_examples(prep, h, ["train"], "val")
    out["n_train"], out["n_val"] = len(ex.yf), len(ex.ye)
    p, _, _ = persistence.predict(ex.Xe)
    out["val"][BASELINE] = regression_metrics(ex.ye, p)
    preds.append(_rows("val", h, BASELINE, ex, p, None, None))
    for name, grid in _grids(cfg).items():
        best = None
        for params in grid:
            m = _fit(name, params, ex, prep, early=True)
            p, lo, hi = m.predict(ex.Xe, ex.Me)
            score = regression_metrics(ex.ye, p)
            rmse = score["RMSE"]
            out["tuning"].append({"horizon_h": h, "model": name, "params": json.dumps(params, sort_keys=True),
                                  "val_RMSE": rmse, "val_MAE": score["MAE"], "val_sMAPE": score["sMAPE"],
                                  "AIC": getattr(m, "aic", None), "BIC": getattr(m, "bic", None),
                                  "best_iteration": int(m.est.best_iteration) + 1 if name == "XGBoost" else None})
            if best is None or rmse < best[0]:
                best = (rmse, params, m)
        rmse, params, m = best
        if name in TS_MODELS:                       # the grid loop left a different spec bound
            m.bind(ex.ctx.passes, ex.enc)
        m.calibrate_interval(ex.Xe, ex.Me, ex.ye, cfg.pi_level)
        if name == "XGBoost":
            params = {**params, "n_trees": int(m.est.best_iteration) + 1}
        out["params"][name], out["interval_q"][name] = params, m.interval_q
        p, lo, hi = m.predict(ex.Xe, ex.Me)
        out["val"][name] = regression_metrics(ex.ye, p, lo, hi)
        preds.append(_rows("val", h, name, ex, p, lo, hi))
    chosen, beats = select(out["val"])
    out["chosen"], out["chosen_beats_persistence"] = chosen, beats
    log(f"  h={h:>2}: validation RMSE " + ", ".join(f"{n} {out['val'][n]['RMSE']:.2f}" for n in out["val"])
        + f" -> chosen {chosen}" + ("" if beats else " (none beat persistence on RMSE and MAE)"))

    # ---- B. test: refit on train + validation, evaluate once ------------------------------
    ex = make_examples(prep, h, ["train", "val"], "test")
    out["n_test"] = len(ex.ye)
    p, _, _ = persistence.predict(ex.Xe)
    out["test"][BASELINE] = regression_metrics(ex.ye, p)
    out["aqi"][BASELINE] = aqi_report(ex.ye, p)
    preds.append(_rows("test", h, BASELINE, ex, p, None, None))
    for name in MODELS:
        params = dict(out["params"][name])
        n_trees = params.pop("n_trees", None)
        m = _fit(name, params, ex, prep, n_trees=n_trees)
        m.pi_level = cfg.pi_level
        if name not in TS_MODELS:
            m.interval_q = out["interval_q"][name]
        p, lo, hi = m.predict(ex.Xe, ex.Me)
        out["test"][name] = regression_metrics(ex.ye, p, lo, hi)
        out["aqi"][name] = aqi_report(ex.ye, p)
        preds.append(_rows("test", h, name, ex, p, lo, hi))
        if name == "XGBoost":
            imp = pd.Series(m.est.feature_importances_, index=ex.cols).sort_values(ascending=False)
            out["xgb_importance"] = imp.round(4).to_dict()
            out["xgb_shap"] = xgb_shap(m, ex.Me, ex.cols)
    out["predictions"] = pd.concat(preds, ignore_index=True)
    log(f"        test RMSE " + ", ".join(f"{n} {out['test'][n]['RMSE']:.2f}" for n in out["test"])
        + f"  ({time.time() - t0:.0f} s)")
    return out


def xgb_shap(m, M: np.ndarray, cols: list) -> dict:
    """Mean |SHAP value| per feature on the given rows (XGBoost's exact TreeSHAP, no extra
    package). The model predicts log(PM2.5 / current level), so a value is a feature's average
    contribution to that log ratio: comparable across features, not in ug/m3."""
    try:
        contrib = m.est.get_booster().predict(xgb.DMatrix(M), pred_contribs=True)[:, :-1]   # last column: bias
    except Exception:
        return {}
    return pd.Series(np.abs(contrib).mean(axis=0), index=cols).sort_values(ascending=False).round(5).to_dict()


def walk_forward(prep: Prepared, results: list, folds: int = 4, min_fit_frac: float = 0.5,
                 models: list | None = None, log=print) -> pd.DataFrame:
    """Rolling-origin (expanding window) evaluation inside train + validation; test is not touched.

    The train + validation days are cut at `folds` origins, the first after `min_fit_frac` of
    them. At each origin every model is refitted on all days before it, with the settings
    tuned on validation, and scored on the days up to the next origin. The spread of the
    scores across origins shows how stable each model is over time."""
    P = prep.passes
    tv = P["split"].isin(["train", "val"])
    days = np.sort(P.loc[tv, "date_local"].unique())
    first = int(np.ceil(len(days) * min_fit_frac))
    folds = max(1, min(folds, len(days) - first))
    edges = np.linspace(first, len(days), folds + 1).round().astype(int)
    names = [BASELINE] + (models or MODELS)
    rows = []
    for k in range(folds):
        fit_days, ev_days = days[:edges[k]], days[edges[k]:edges[k + 1]]
        if len(ev_days) == 0 or len(fit_days) == 0:
            continue
        split = np.where(tv & P["date_local"].isin(fit_days), "train",
                         np.where(tv & P["date_local"].isin(ev_days), "val", "none"))
        sub = Prepared(prep.cfg, prep.df, P.assign(split=split), prep.index, prep.qc_report, prep.ctx)
        for r in results:
            h = r["horizon_h"]
            ex = make_examples(sub, h, ["train"], "val")
            if len(ex.ye) == 0:
                continue
            info = {"fold": k + 1, "fit_from": str(fit_days[0]), "fit_to": str(fit_days[-1]),
                    "eval_from": str(ev_days[0]), "eval_to": str(ev_days[-1]), "horizon_h": h}
            for name in names:
                if name == BASELINE:
                    p, lo, hi = Baseline().predict(ex.Xe)
                else:
                    params = dict(r["params"][name])
                    n_trees = params.pop("n_trees", None)
                    m = _fit(name, params, ex, sub, n_trees=n_trees)
                    m.pi_level = prep.cfg.pi_level
                    if name not in TS_MODELS:
                        m.interval_q = r["interval_q"].get(name)
                    p, lo, hi = m.predict(ex.Xe, ex.Me)
                rows.append({**info, "model": name, **regression_metrics(ex.ye, p, lo, hi)})
        log(f"  walk-forward fold {k + 1}/{folds}: fit to {fit_days[-1]}, scored {ev_days[0]} .. {ev_days[-1]}")
    return pd.DataFrame(rows)


def ts_results(prep: Prepared, name: str, params: dict, splits=("train", "val")):
    """Refit SARIMAX or BSTS on the hourly series of `splits` and return the statsmodels results,
    for its coefficient table (.summary()) and, for BSTS, its components (.plot_components())."""
    import warnings
    fit_p = prep.passes[prep.passes["split"].isin(list(splits))]
    enc = fit_encodings(fit_p, prep.cfg.te_smoothing)
    m = make_ts(name, params, prep.cfg.timezone, prep.cfg.ts_maxiter)
    series = hourly_series(fit_p, enc)
    series = series.loc[series.first_valid_index():series.last_valid_index()]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = m._model(series).fit(disp=False, maxiter=prep.cfg.ts_maxiter)
    res.aq_index = series.index                     # the model runs on positions; keep the hours for plots
    return res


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
        m = _fit(name, params, ex, prep, n_trees=n_trees, gpr_n=cfg.gpr_max_train_loco)
        p, _, _ = m.predict(ex.Xe, ex.Me)
        r = regression_metrics(ex.ye, p)
        pers = regression_metrics(ex.ye, Baseline().predict(ex.Xe)[0])
        rows.append({"horizon_h": h, "corridor_left_out": k, "model": name, "n": r["n"], "MAE": r["MAE"],
                     "RMSE": r["RMSE"], "MBE": r["MBE"], "persistence_RMSE": pers["RMSE"]})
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
                  pd.DataFrame(), enc, imp, cols, allp, prep.ctx, (("all",), None))
    params = dict(params)
    n_trees = params.pop("n_trees", None)
    m = _fit(name, params, ex, prep, n_trees=n_trees)
    m.pi_level = cfg.pi_level
    if name not in TS_MODELS:
        m.interval_q = interval_q
    return {"model": m, "encodings": enc, "imputer": imp, "columns": cols, "n_rows": int(len(y))}
