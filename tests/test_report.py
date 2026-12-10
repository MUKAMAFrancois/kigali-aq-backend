"""The thesis outputs: alert scoring, REMA station comparison and forecasting, table export."""
import numpy as np
import pandas as pd

from pathlib import Path

from scipy import stats

from aqml import rema, report
from aqml.config import Config
from aqml.pipeline import metrics_table, quick
from aqml.evaluate import aqi_report, alert_metrics


def test_alert_metrics_counts_hits_misses_and_false_alarms():
    y = np.array([10, 40, 50, 20, 36])
    p = np.array([40, 45, 20, 10, 35.5])
    a = alert_metrics(y, p)
    assert (a["TP"], a["FP"], a["FN"], a["TN"]) == (2, 1, 1, 1)
    assert a["precision"] == a["recall"] == 2 / 3
    assert aqi_report(y, p)["alert"] == a


def test_alert_metrics_without_episodes_is_undefined_not_zero():
    a = alert_metrics([10, 12], [11, 13])
    assert a["events"] == 0 and np.isnan(a["recall"]) and np.isnan(a["F1"])


def _stations(days=30, seed=0):
    """Two stations with a daily cycle and persistence, plus one export glitch and one inverted hour."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-03-01", periods=24 * days, freq="h", tz="UTC")
    rows = []
    for k, s in enumerate(["A", "B"]):
        e = np.zeros(len(t))
        for i in range(1, len(t)):
            e[i] = 0.8 * e[i - 1] + rng.normal(0, 3)
        pm = (30 + 10 * k + 12 * np.sin(2 * np.pi * (t.hour.to_numpy() - 6) / 24) + e).clip(1)
        rows.append(pd.DataFrame({"station": s, "time": t, "pm25": pm, "pm10": pm * 1.3}))
    r = pd.concat(rows, ignore_index=True)
    r.loc[5, "pm25"] = 7e10
    r.loc[6, "pm10"] = r.loc[6, "pm25"] / 2
    return r


def test_rema_quality_control_removes_glitches_and_inverted_hours():
    r, q = rema.clean(_stations(), Config(data_dir=Path(".")))
    q = q.set_index("station")
    assert (q.loc["A", "out_of_range"], q.loc["A", "pm25_above_pm10"]) == (1, 1)
    assert q.loc["All", "kept"] == len(r) == 2 * 24 * 30 - 2 and r["pm25"].max() < 1000


def test_distribution_stats_match_scipy():
    x = np.random.default_rng(1).gamma(2.0, 10.0, 5000)
    d = rema.distribution_stats({"x": pd.Series(x)}).loc["x"]
    assert np.isclose(d["mean"], x.mean()) and np.isclose(d["variance"], x.var(ddof=1))
    assert np.isclose(d["skewness"], stats.skew(x, bias=False))
    assert np.isclose(d["kurtosis_excess"], stats.kurtosis(x, bias=False))
    t = rema.distribution_tests({"x": pd.Series(x), "y": pd.Series(x + 5)}, "x")
    assert t.loc[0, "median_difference"] < 0 and t.loc[0, "KS_p"] < 0.01


def test_rema_forecast_runs_the_thesis_models_on_station_series():
    cfg = quick(Config(data_dir=Path(".")))
    cfg.xgb_grid, cfg.ts_maxiter, cfg.gpr_max_train = cfg.xgb_grid[:1], 30, 100
    r, _ = rema.clean(_stations(), cfg)
    out = rema.forecast(r, cfg, horizons=(1,), log=lambda *_: None)
    res = out["results"][0]
    assert set(res["test"]) == {"Persistence", "SARIMAX", "XGBoost", "SVR", "BSTS", "GPR"}
    assert list(out["splits"].index) == ["train", "val", "test"]
    m = metrics_table(out["results"])
    assert m["RMSE"].notna().all() and res["chosen"] in res["test"]
    assert res["test"]["XGBoost"]["RMSE"] < res["test"]["Persistence"]["RMSE"]


def test_tables_are_written_as_csv_and_latex(tmp_path):
    df = pd.DataFrame({"model": ["SARIMAX", "XGB_1"], "RMSE": [11.7311, 12.5], "share_%": [5.0, np.nan]})
    report.save_table(df, tmp_path, "t", "A & B")
    tex = (tmp_path / "t.tex").read_text()
    assert r"\toprule" in tex and r"XGB\_1" in tex and "11.73" in tex and r"A \& B" in tex and r"share\_\%" in tex
    assert pd.read_csv(tmp_path / "t.csv").shape == (2, 3)
