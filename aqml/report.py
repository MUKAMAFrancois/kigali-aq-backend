"""Tables for the thesis (Chapter Four), built from a pipeline run.

Monitoring results (objectives 1 and 2)
  collection_summary   what was collected: readings, days, sessions, completeness, passes
  qc_table             what quality control removed, and why
  corridor_summary     coverage and PM2.5 level per corridor
  descriptive_stats    every measured variable: n, mean, sd, quantiles (valid values only)
  time_of_day          mean PM2.5 per corridor and time-of-day class, weekday and weekend
  who_exceedance       days above the WHO 2021 24-hour guideline, AQI category shares
  correlations         Spearman correlation of PM2.5 with the gases and the weather

Forecasting results (objective 3)
  selection_table      per horizon: candidates' validation scores, the one chosen and why
  tuning_table         every tuning candidate tried, with its validation score (and AIC / BIC)
  aqi_class_table      per class precision / recall / F1 of every model (alerts by category)
  alert_table          the alert as a yes / no decision, every model against persistence
  corridor_metrics     test error per corridor: is the model consistent across places?

data_sufficiency() lists what a dataset is too small or too patchy for, before the run.
save_table() writes a table as CSV and as a LaTeX tabular (booktabs) for the thesis.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import AQI_LABELS, BASELINE, aqi_category, breakdown

VARIABLES = {"pm25": "PM2.5 (ug/m3)", "pm10": "PM10 (ug/m3)", "co": "CO (ppm)", "no2": "NO2 (ppm)",
             "so2": "SO2 (ppm)", "co2": "CO2 (ppm)", "temperature": "Temperature (C)",
             "humidity": "Relative humidity (%)", "pressure": "Pressure (hPa)"}
WHO_24H_PM25 = 15.0           # WHO 2021 air-quality guideline, 24-hour mean
WHO_ANNUAL_PM25 = 5.0         # WHO 2021 annual guideline (the study period is far shorter than a year)
# time-of-day classes (thesis Table 3.5), local hours [start, end)
TIME_CLASSES = [("Early morning", 5, 7), ("Morning", 7, 10), ("Noon / afternoon", 10, 16),
                ("Evening", 16, 20), ("Night", 20, 29)]


# ------------------------------------------------------------------------------- monitoring
def valid_readings(prep) -> pd.DataFrame:
    """The readings with every value that failed quality control set to missing: PM where the
    PM checks failed, the weather where the weather checks failed, a gas outside its range."""
    d = prep.df.copy()
    d.loc[~d["pm_valid"], ["pm25", "pm10"]] = np.nan
    d.loc[~d["weather_valid"], ["temperature", "humidity", "pressure"]] = np.nan
    for g in ("co", "no2", "so2", "co2"):
        lo, hi = prep.cfg.ranges[g]
        d.loc[~d[g].between(lo, hi), g] = np.nan
    d["time_local"] = d["event_time"].dt.tz_convert(prep.cfg.timezone)
    return d


def collection_summary(prep) -> pd.DataFrame:
    rep, df, P = prep.qc_report, prep.df, prep.passes
    local = df["event_time"].dt.tz_convert(prep.cfg.timezone)
    cov = rep.get("coverage", {})
    rows = [
        ("Devices", ", ".join(sorted(df["device_id"].astype(str).unique()))),
        ("First reading (local)", f"{local.min():%Y-%m-%d %H:%M}"),
        ("Last reading (local)", f"{local.max():%Y-%m-%d %H:%M}"),
        ("Days with data", int(local.dt.date.nunique())),
        ("Readings received", f"{rep['rows_in']:,}"),
        ("Field sessions (runs)", cov.get("runs")),
        ("Expected readings in those runs", f"{cov.get('expected_rows', 0):,}"),
        ("Completeness (%)", cov.get("completeness_pct")),
        ("Readings with valid PM", f"{rep['pm_valid_rows']:,}"),
        ("Readings with valid PM and GPS", f"{rep['pm_and_gps_valid_rows']:,}"),
        ("Readings on a study corridor", f"{rep['on_route_rows']:,}"),
        ("Road-segment passes", f"{rep['passes']:,}"),
        ("Segments with at least one pass", f"{P['segment_id'].nunique()} of {len(prep.index.seg)}"),
    ]
    for k in ("train", "val", "test"):
        rows.append((f"Passes in {k}", f"{rep['passes_by_split'].get(k, 0):,}"))
    return pd.DataFrame(rows, columns=["Item", "Value"]).set_index("Item")


def qc_table(prep) -> pd.DataFrame:
    rep = prep.qc_report
    rows = []
    for group in ("identity", "pm", "gps", "weather", "gases"):
        for k, v in rep.get(group, {}).items():
            if k != "valid_rows":
                rows.append({"check": group, "flag": k.replace("_", " "), "readings": int(v),
                             "share_%": round(100 * v / rep["rows_in"], 2) if rep["rows_in"] else np.nan})
    gaps = rep.get("coverage", {}).get("gaps", {})
    for k, v in gaps.get("by_bucket", {}).items():
        rows.append({"check": "gaps", "flag": f"gaps of {k.replace('_', ' ')}", "readings": int(v), "share_%": np.nan})
    return pd.DataFrame(rows)


def corridor_summary(prep) -> pd.DataFrame:
    d, P = prep.df[prep.df["on_route"]], prep.passes
    segs = prep.index.seg.groupby("corridor_id").size()
    g = P.groupby("corridor_id")
    out = pd.DataFrame({
        "segments": segs,
        "segments_covered": g["segment_id"].nunique(),
        "readings_on_route": d.groupby("corridor_id").size(),
        "passes": g.size(),
        "days": g["date_local"].nunique(),
        "PM2.5_mean": g["pm25"].mean(),
        "PM2.5_median": g["pm25"].median(),
        "PM2.5_p95": g["pm25"].quantile(0.95),
    })
    return out.fillna({"segments_covered": 0, "readings_on_route": 0, "passes": 0, "days": 0}).round(1)


def descriptive_stats(prep, by: str | None = None) -> pd.DataFrame:
    """n, mean, sd and quantiles of every measured variable over the valid readings; `by` may be
    "corridor_id" (on-route readings only) or None (all readings)."""
    d = valid_readings(prep)
    cols = [c for c in VARIABLES if c in d.columns]
    stat = lambda x: pd.Series({"n": x.notna().sum(), "mean": x.mean(), "sd": x.std(), "min": x.min(),
                                "p25": x.quantile(0.25), "median": x.median(), "p75": x.quantile(0.75),
                                "p95": x.quantile(0.95), "max": x.max()})
    if by is None:
        t = pd.DataFrame({VARIABLES[c]: stat(d[c]) for c in cols}).T
    else:
        d = d[d["on_route"]]
        t = pd.concat({k: pd.DataFrame({VARIABLES[c]: stat(g[c]) for c in cols}).T
                       for k, g in d.groupby(by)}, names=[by, "variable"])
    t["n"] = t["n"].astype(int)
    return t.round(3)


def time_class(hour_local) -> np.ndarray:
    h = np.asarray(hour_local, float)
    h = np.where(h < 5, h + 24, h)
    out = np.empty(len(h), dtype=object)
    for name, a, b in TIME_CLASSES:
        out[(h >= a) & (h < b)] = name
    return out


def time_of_day(prep) -> pd.DataFrame:
    """Mean PM2.5 of the passes per corridor and time-of-day class, split weekday / weekend
    (n in brackets is the number of passes behind each mean)."""
    P = prep.passes.assign(time_class=time_class(prep.passes["hour_local"]),
                           day=np.where(pd.to_datetime(prep.passes["date_local"]).dt.dayofweek >= 5, "weekend", "weekday"))
    order = [n for n, _, _ in TIME_CLASSES]
    t = P.pivot_table(index=["corridor_id", "day"], columns="time_class", values="pm25", aggfunc="mean")
    n = P.pivot_table(index=["corridor_id", "day"], columns="time_class", values="pm25", aggfunc="size")
    cols = [c for c in order if c in t.columns]
    return t[cols].round(1).astype(str).where(n[cols].isna(), t[cols].round(1).astype(str) + " (" +
                                              n[cols].fillna(0).astype(int).astype(str) + ")").replace("nan", "")


def who_exceedance(prep) -> pd.DataFrame:
    """Daily means of the valid PM2.5 readings, per corridor and for all corridors together,
    against the WHO 2021 24-hour guideline, with the share of passes in each AQI category.

    A mobile device measures each road for minutes a day, so a "daily mean" here is the mean
    of that day's readings, not a 24-hour average: it indicates, it does not certify."""
    d = valid_readings(prep)
    d = d[d["on_route"] & d["pm25"].notna()].assign(day=lambda x: x["time_local"].dt.date)
    rows = {}
    for k, g in [("All corridors", d)] + list(d.groupby("corridor_id")):
        daily = g.groupby("day")["pm25"].mean()
        P = prep.passes if k == "All corridors" else prep.passes[prep.passes["corridor_id"] == k]
        cats = pd.Series(aqi_category(P["pm25"])).value_counts(normalize=True)
        rows[k] = {"days": len(daily), "mean_of_daily_means": daily.mean(),
                   f"days_above_{WHO_24H_PM25:g}_%": 100 * (daily > WHO_24H_PM25).mean(),
                   "max_daily_mean": daily.max(),
                   **{f"passes_{c}_%": 100 * cats.get(c, 0.0) for c in AQI_LABELS}}
    t = pd.DataFrame(rows).T
    return t.loc[:, (t != 0).any()].round(1)


def correlations(prep, method: str = "spearman") -> pd.DataFrame:
    d = valid_readings(prep)
    cols = [c for c in VARIABLES if c in d.columns and d[c].notna().sum() > 10]
    return d[cols].corr(method=method).round(2)


# ------------------------------------------------------------------------------- forecasting
def selection_table(results: list) -> pd.DataFrame:
    rows = []
    for r in results:
        h, c = r["horizon_h"], r["chosen"]
        v = r["val"]
        rows.append({"horizon_h": h, "chosen": c, "beats_persistence_on_val": r["chosen_beats_persistence"],
                     "val_RMSE": v[c]["RMSE"], "val_MAE": v[c]["MAE"],
                     "persistence_val_RMSE": v[BASELINE]["RMSE"], "persistence_val_MAE": v[BASELINE]["MAE"],
                     "test_RMSE": r["test"][c]["RMSE"], "persistence_test_RMSE": r["test"][BASELINE]["RMSE"],
                     "n_train": r.get("n_train"), "n_val": r.get("n_val"), "n_test": r.get("n_test"),
                     "settings": str(r["params"].get(c, {}))})
    return pd.DataFrame(rows).round(3)


def tuning_table(results: list) -> pd.DataFrame:
    t = pd.DataFrame([row for r in results for row in r.get("tuning", [])])
    if t.empty:
        return t
    t["best"] = t.groupby(["horizon_h", "model"])["val_RMSE"].transform("min") == t["val_RMSE"]
    return t.round(3)


def aqi_class_table(results: list) -> pd.DataFrame:
    rows = []
    for r in results:
        for model, rep in r["aqi"].items():
            for c, v in rep["per_class"].items():
                rows.append({"horizon_h": r["horizon_h"], "model": model, "class": c, **v})
            rows.append({"horizon_h": r["horizon_h"], "model": model, "class": "macro average",
                         "F1": rep["macro_F1"], "accuracy": rep["accuracy"]})
    return pd.DataFrame(rows).round(3)


def alert_table(results: list) -> pd.DataFrame:
    rows = [{"horizon_h": r["horizon_h"], "model": m, **rep["alert"]}
            for r in results for m, rep in r["aqi"].items() if "alert" in rep]
    return pd.DataFrame(rows).round(3)


def corridor_metrics(preds: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    """Error per corridor, every model and horizon. `RMSE_cv` is the coefficient of variation of
    a model's RMSE across corridors (lower = more consistent across places)."""
    t = breakdown(preds[preds["split"] == split], "corridor_id")
    cv = t.groupby(["model", "horizon_h"])["RMSE"].agg(lambda x: x.std() / x.mean()).rename("RMSE_cv")
    return t.join(cv, on=["model", "horizon_h"]).round(3)


# ------------------------------------------------------------------------------- checks
def data_sufficiency(prep, min_days: int = 21) -> list[str]:
    """Problems to know about before reading the results (an empty list: none found)."""
    msgs, P = [], prep.passes
    days = P["date_local"].nunique()
    if days < min_days:
        msgs.append(f"only {days} days of passes; at least {min_days} are needed for a 70/15/15 split "
                    "with a test period of 3 days or more")
    for k in ("train", "val", "test"):
        n = int((P["split"] == k).sum())
        if n == 0:
            msgs.append(f"no passes in {k}")
        elif n < 100:
            msgs.append(f"only {n} passes in {k}")
    test_c = set(P.loc[P["split"] == "test", "corridor_id"])
    missing = [c for c in prep.index.corridors if c not in test_c]
    if missing:
        msgs.append(f"corridors with no test passes (no per-corridor test result): {missing}")
    if prep.qc_report["rows_in"] and prep.qc_report["on_route_rows"] < 0.5 * prep.qc_report["rows_in"]:
        msgs.append(f"only {prep.qc_report['on_route_rows']:,} of {prep.qc_report['rows_in']:,} readings are on a "
                    "study corridor: check the GPS (a device at a fixed place gives frozen-GPS readings, which are dropped)")
    hours = P["hour_local"].astype(int)
    if hours.nunique() < 8:
        msgs.append(f"passes cover only {hours.nunique()} hours of the day")
    return msgs


# ------------------------------------------------------------------------------- export
def _tex_escape(v) -> str:
    s = str(v)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def to_latex(df: pd.DataFrame, caption: str = "", label: str = "", digits: int = 2) -> str:
    """A booktabs tabular (no extra package needed to build it: pandas' own needs jinja2)."""
    d = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    fmt = lambda v: "" if pd.isna(v) else (f"{v:,.{digits}f}" if isinstance(v, (float, np.floating)) else _tex_escape(v))
    lines = [r"\begin{table}[htbp]", r"\centering"]
    if caption:
        lines.append(rf"\caption{{{_tex_escape(caption)}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines += [r"\begin{tabular}{" + "l" * d.shape[1] + "}", r"\toprule",
              " & ".join(_tex_escape(c) for c in d.columns) + r" \\", r"\midrule"]
    lines += [" & ".join(fmt(v) for v in row) + r" \\" for row in d.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def save_table(df: pd.DataFrame, out_dir, name: str, caption: str = "", digits: int = 2) -> Path:
    """Write <out_dir>/<name>.csv and <name>.tex; returns the CSV path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=not isinstance(df.index, pd.RangeIndex))
    (out / f"{name}.tex").write_text(to_latex(df, caption, f"tab:{name}", digits), encoding="utf-8")
    return out / f"{name}.csv"
