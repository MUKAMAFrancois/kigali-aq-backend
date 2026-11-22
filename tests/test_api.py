"""Every endpoint against the CSV store: synthetic history + 70 minutes of simulated live data."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import main
from app.cache import cache
from app.store import CsvStore
from app.settings import settings
from scripts.live_simulator import DeviceSimulator


@pytest.fixture(scope="module")
def client():
    cache.clear()
    store = CsvStore(settings.csv_path, settings.local_state_dir)
    sim = DeviceSimulator("C4", "DEMO_001", seed=1)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    rows = []
    for k in range(140, 0, -1):                        # last 70 minutes, one reading per 30 s
        t = now - timedelta(seconds=30 * k)
        rows.append({**sim.reading(t), "received_at": (t + timedelta(seconds=4)).isoformat()})
    store.insert_readings(rows)
    main.STATE["svc"] = main.build_service(store)
    with TestClient(main.app) as c:
        yield c


def test_health_and_model(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["supabase"] == "ok"
    m = client.get("/model").json()
    assert m["horizons_h"] == [1, 6, 12, 24] and m["observed_hours_local"] == [8, 21] and m["source"] == "bundled"


def test_device_status_on_c4(client):
    d = client.get("/device/status").json()
    assert d["status"] == "online" and d["seconds_since"] < 120
    assert d["corridor_id"] == "C4" and d["dist_to_segment_m"] < 150


def test_latest_readings(client):
    rs = client.get("/readings/latest", params={"minutes": 60}).json()["readings"]
    assert 100 <= len(rs) <= 121
    t = [pd.Timestamp(r["sampled_at"]) for r in rs]
    assert t == sorted(t) and {"pm25", "pm10", "temp_c", "csq", "gas_warm"} <= set(rs[0])


def test_segments_with_history(client):
    s = client.get("/segments").json()["segments"]
    assert len(s) == 226 and len(s[0]["coords"]) >= 3
    assert sum(x["observed_n"] > 0 for x in s) > 200


def test_forecast_all(client):
    f = client.get("/forecast/all").json()
    assert [x["horizon_h"] for x in f["forecasts"]] == [1, 6, 12, 24]
    gen = pd.Timestamp(f["generated_at"])
    for x in f["forecasts"]:
        assert pd.Timestamp(x["target_time"]) - gen == pd.Timedelta(hours=x["horizon_h"])
        assert x["predicted_pm25"] > 0 and isinstance(x["in_observed_hours"], bool)
    assert f["location"]["corridor_id"] == "C4"
    venue = client.get("/forecast/all", params={"lat": -1.9441, "lon": 30.0619}).json()
    assert venue["location"]["segment_id"].startswith("C3")
    assert client.get("/forecast/all", params={"lat": -1.94}).status_code == 422


def test_forecast_map(client):
    m = client.get("/forecast/map", params={"horizon": 6}).json()
    assert m["horizon_h"] == 6 and len(m["segments"]) == 226
    assert client.get("/forecast/map", params={"horizon": 3}).status_code == 422


def test_metrics(client):
    mm = client.get("/metrics/models").json()
    assert any(r["chosen"] for r in mm["models"])
    live = client.get("/metrics/live").json()
    assert live["summary"]["n"] == len(live["pairs"])


def test_live_accuracy_uses_saved_forecasts(client):
    """A forecast saved 1 h ago for now is matched with the readings measured now."""
    svc = main.STATE["svc"]
    now = pd.Timestamp.now(tz="UTC").floor("min") - pd.Timedelta(minutes=10)
    svc.store.insert_predictions([{"generated_at": now - pd.Timedelta(hours=1), "target_time": now, "horizon_h": 1,
                                   "device_id": "DEMO_001", "predicted_pm25": 30.0, "model_version": "test"}])
    live = client.get("/metrics/live").json()
    assert live["summary"]["n"] >= 1 and live["pairs"][-1]["observed"] > 0


def test_history(client):
    d = client.get("/profiles/diurnal").json()["corridors"]
    assert set(d) == {"C1", "C2", "C3", "C4", "C5"} and min(x["hour"] for x in d["C3"]) >= 8
    assert len(client.get("/history/daily").json()["rows"]) > 100
    assert len(client.get("/history/top-segments", params={"limit": 5}).json()["segments"]) == 5


def test_system_health(client):
    h = client.get("/health/system").json()
    assert h["freshness_s"] < 120 and 0 <= h["csq"] <= 31 and 0.9 <= h["gps_fix_rate"] <= 1


def test_unknown_device_is_404(client):
    assert client.get("/device/status", params={"device_id": "NOPE"}).status_code == 404


def test_swagger(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/forecast/all", "/forecast/map", "/segments", "/metrics/models", "/health/system"} <= set(paths)
