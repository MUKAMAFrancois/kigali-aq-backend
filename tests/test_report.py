"""The thesis outputs: alert scoring, calibration against a reference station, table export."""
import numpy as np
import pandas as pd

from aqml import calibration, report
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


def _colocation(seed=0):
    """A sensor that reads 1.4x the reference + 3, more so when humid; a second period drifts."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2026-08-01", periods=24 * 20, freq="h", tz="UTC")
    t = t[(t < "2026-08-12") | (t >= "2026-08-18")]                          # two co-location periods
    ref = 20 + 10 * np.sin(np.arange(len(t)) / 5) + rng.normal(0, 2, len(t)).clip(-5, 5)
    rh = rng.uniform(40, 90, len(t))
    drift = np.where(t >= "2026-08-18", 6.0, 0.0)
    sensor = 1.4 * ref + 3 + 0.1 * (rh - 60) + drift + rng.normal(0, 1, len(t))
    rows = []
    for ti, s, h in zip(t, sensor, rh):                                       # 60 device readings per hour
        for k in range(60):
            rows.append({"device_id": "AQ_Station", "datetime": ti + pd.Timedelta(seconds=30 * k), "pm25": s,
                         "temperature": 24.0, "humidity": h})
    return pd.DataFrame(rows), pd.DataFrame({"datetime": t, "pm25": ref})


def test_calibration_beats_raw_and_flags_drift():
    readings, ref = _colocation()
    hourly = calibration.colocate(readings, ref)
    assert list(hourly["check"].unique()) == ["initial", "check 1"]
    res = calibration.calibrate(hourly)
    v = res["scores"].query("set == 'validation'").set_index("model")
    assert res["acceptable"] and v.loc[res["chosen"], "RMSE"] < v.loc["Raw", "RMSE"] / 3
    d = calibration.drift(hourly, res).set_index("period")
    assert not d.loc["initial", "recalibrate"] and d.loc["check 1", "recalibrate"]
    out = calibration.apply(readings.head(5), res["models"][res["chosen"]])
    assert (out["pm25_raw"] == readings["pm25"].head(5)).all() and (out["pm25"] < out["pm25_raw"]).all()


def test_tables_are_written_as_csv_and_latex(tmp_path):
    df = pd.DataFrame({"model": ["SARIMAX", "XGB_1"], "RMSE": [11.7311, 12.5], "share_%": [5.0, np.nan]})
    report.save_table(df, tmp_path, "t", "A & B")
    tex = (tmp_path / "t.tex").read_text()
    assert r"\toprule" in tex and r"XGB\_1" in tex and "11.73" in tex and r"A \& B" in tex and r"share\_\%" in tex
    assert pd.read_csv(tmp_path / "t.csv").shape == (2, 3)
