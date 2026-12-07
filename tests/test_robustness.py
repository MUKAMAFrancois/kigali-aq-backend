"""The API stays up without a usable model; XGBoost models survive a save/load round trip."""
import json
import shutil

import numpy as np
from fastapi.testclient import TestClient

from aqml.export import save_bundle
from aqml.models import make_xgb
from aqml.predict import Forecaster, load_bundle
from app import main
from app.cache import cache
from app.settings import settings
from app.store import CsvStore


def test_api_starts_without_a_model(tmp_path, monkeypatch):
    broken = tmp_path / "artifacts"
    shutil.copytree(settings.local_artifacts, broken)
    (broken / "models" / "model_h1.joblib").write_bytes(b"corrupted")
    monkeypatch.setattr(settings, "local_artifacts", broken)
    cache.clear()
    main.STATE["svc"] = main.build_service(CsvStore(settings.csv_path, tmp_path / "state"))
    with TestClient(main.app) as c:
        h = c.get("/health").json()
        assert h["status"] == "degraded" and h["model_version"] == "unavailable" and h["model_error"]
        r = c.get("/forecast/all")
        assert r.status_code == 503 and "model unavailable" in r.json()["detail"]
    main.STATE.pop("svc")
    cache.clear()


def test_xgboost_saved_as_native_json(tmp_path):
    # whichever model the bundled artifacts chose, an XGBoost one must round-trip as JSON
    b = Forecaster.load(settings.local_artifacts).models[6]
    rng = np.random.default_rng(0)
    M = rng.normal(size=(200, len(b["columns"])))
    y, base = np.exp(rng.normal(3, 0.3, 200)), np.full(200, 30.0)
    model = make_xgb({"max_depth": 3, "learning_rate": 0.1}, seed=0, n_trees=20).fit(M, y, base)
    before = model._predict_log(M[:5])[0]
    save_bundle(tmp_path, 6, model, b["imputer"], b["columns"])
    assert (tmp_path / "model_h6.xgb.json").exists()
    assert json.loads((tmp_path / "model_h6.xgb.json").read_text())       # real JSON, not a pickle
    after = load_bundle(tmp_path, 6)["model"]._predict_log(M[:5])[0]
    np.testing.assert_allclose(before, after, rtol=1e-6)


def test_time_series_model_forecasts_from_a_short_live_window():
    """Live, the API has only the device's last hours. On such a window a calendar column can
    be constant (all weekday, all rush hour), which statsmodels refuses beside SARIMAX's
    constant; and with no full hour before the cutoff the forecast falls back to the segment's
    usual level with a training-sized interval, not an absurd one."""
    import pandas as pd
    from aqml.data import load_readings
    fc = Forecaster.load(settings.local_artifacts)
    assert {b["model"].kind for b in fc.models.values()} & {"ts"}, "bundled models are no longer time-series"
    r = load_readings(settings.csv_path)
    now = r["event_time"].max()
    for hours in (1, 3):
        short = r[(r["event_time"] > now - pd.Timedelta(hours=hours)) & (r["event_time"] <= now)].reset_index(drop=True)
        out = fc.forecast(short, lat=-1.9581262, lon=30.0642276, now=now)
        assert np.isfinite(out["predicted_pm25"]).all() and (out["predicted_pm25"] > 0).all()
        assert (out["lower"] <= out["predicted_pm25"]).all() and (out["predicted_pm25"] <= out["upper"]).all()
        assert (out["upper"] < 150).all()
