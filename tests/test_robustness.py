"""The API stays up without a usable model; XGBoost models survive a save/load round trip."""
import json
import shutil

import numpy as np
from fastapi.testclient import TestClient

from aqml.export import save_bundle
from aqml.predict import Forecaster, load_bundle
from app import main
from app.cache import cache
from app.settings import settings
from app.store import CsvStore


def test_api_starts_without_a_model(tmp_path, monkeypatch):
    broken = tmp_path / "artifacts"
    shutil.copytree(settings.local_artifacts, broken)
    (broken / "models" / "model_h6.xgb.json").write_text("corrupted")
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
    fc = Forecaster.load(settings.local_artifacts)
    b = fc.models[6]
    assert type(b["model"].est).__name__ == "XGBRegressor"
    M = np.random.default_rng(0).normal(size=(5, len(b["columns"])))
    before = b["model"]._predict_log(M)[0]
    save_bundle(tmp_path, 6, b["model"], b["imputer"], b["columns"])
    assert (tmp_path / "model_h6.xgb.json").exists()
    assert json.loads((tmp_path / "model_h6.xgb.json").read_text())       # real JSON, not a pickle
    after = load_bundle(tmp_path, 6)["model"]._predict_log(M)[0]
    np.testing.assert_allclose(before, after, rtol=1e-6)
