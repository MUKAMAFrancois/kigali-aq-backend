"""Every endpoint against the CSV store: the study-window history + 70 minutes of simulated live data."""
import csv
import io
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
    sim = DeviceSimulator("C4", "TEST_001", seed=1)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    # last 70 minutes, one reading per 30 s; the simulator drops the ones that fall in a
    # dead zone, exactly as the device does, so the series has real gaps in it
    rows = [r for k in range(140, 0, -1) if (r := sim.reading(now - timedelta(seconds=30 * k))) is not None]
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
    assert 60 <= len(rs) <= 121                       # some readings lost to dead zones
    t = [pd.Timestamp(r["datetime"]) for r in rs]
    assert t == sorted(t)
    assert {"pm25", "pm10", "temperature", "humidity", "pressure",
            "so2", "co2", "co", "no2", "corridor"} <= set(rs[0])
    assert not ({"pm1", "csq", "gas_warm", "queue_len", "boot_id"} & set(rs[0]))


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
                                   "device_id": "TEST_001", "predicted_pm25": 30.0, "model_version": "test"}])
    live = client.get("/metrics/live").json()
    assert live["summary"]["n"] >= 1 and live["pairs"][-1]["observed"] > 0


def test_forecast_history_spans_past_and_future(client):
    """One series per horizon: scored where the target time has passed, still pending
    where it has not, so a single chart runs across "now"."""
    svc = main.STATE["svc"]
    now = pd.Timestamp.now(tz="UTC").floor("min") - pd.Timedelta(minutes=12)
    svc.store.insert_predictions([
        {"generated_at": now - pd.Timedelta(hours=6), "target_time": now, "horizon_h": 6, "device_id": "TEST_001",
         "predicted_pm25": 30.0, "lower": 10.0, "upper": 60.0, "model_version": "test"},
        {"generated_at": now, "target_time": now + pd.Timedelta(hours=6), "horizon_h": 6, "device_id": "TEST_001",
         "predicted_pm25": 33.0, "lower": 12.0, "upper": 64.0, "model_version": "test"}])
    d = client.get("/forecast/history", params={"hours": 24, "ahead": 24}).json()
    assert d["observed"] and d["observed"][-1]["pm25"] > 0
    s6 = next(s for s in d["series"] if s["horizon_h"] == 6)
    scored = [p for p in s6["points"] if p["observed"] is not None]
    pending = [p for p in s6["points"] if p["observed"] is None]
    assert scored and pending
    assert scored[-1]["error"] == round(scored[-1]["predicted"] - scored[-1]["observed"], 2)
    summary = next(x for x in d["summary"] if x["horizon_h"] == 6)
    assert summary["n"] == len(scored) and summary["pending"] == len(pending)
    assert summary["MAE"] >= 0 and 0 <= summary["PI_coverage"] <= 1


def test_forecast_history_sub_hour_window_keeps_the_30s_cadence(client):
    """A 10-minute window is for watching a device come online, so it must not be
    averaged down to the 5-minute bucket the 24 h view uses."""
    d = client.get("/forecast/history", params={"hours": 1 / 6, "ahead": 1}).json()
    assert d["bin"] == "30s"
    t = [pd.Timestamp(o["time"]) for o in d["observed"]]
    assert len(t) > 10 and max(t) - min(t) <= pd.Timedelta(minutes=10)
    assert client.get("/forecast/history", params={"hours": 24}).json()["bin"] == "5min"


def test_history(client):
    d = client.get("/profiles/diurnal").json()["corridors"]
    assert set(d) == {"C1", "C2", "C3", "C4", "C5"} and min(x["hour"] for x in d["C3"]) >= 8
    assert len(client.get("/history/daily").json()["rows"]) > 100
    assert len(client.get("/history/top-segments", params={"limit": 5}).json()["segments"]) == 5


def test_system_health_reports_completeness(client):
    """Reliability now comes from the shape of the series, not from device telemetry."""
    h = client.get("/health/system").json()
    assert h["freshness_s"] < 600
    assert 0 < h["completeness_pct"] <= 100
    assert h["observed_rows"] <= h["expected_rows"]
    assert h["missing_rows"] == h["expected_rows"] - h["observed_rows"]
    assert 0.9 <= h["gps_valid_rate"] <= 1
    assert h["completeness_series"] and {"time", "completeness"} == set(h["completeness_series"][0])
    assert set(h["flags_last_hour"]) == {"pm_invalid", "gps_invalid", "weather_invalid"}
    # the telemetry fields are gone, not merely null
    assert not ({"csq", "csq_series", "queue_len", "dropped_total", "gps_fix_rate"} & set(h))


def test_unknown_device_is_404(client):
    assert client.get("/device/status", params={"device_id": "NOPE"}).status_code == 404


def test_swagger(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/forecast/all", "/forecast/map", "/segments", "/metrics/models", "/health/system"} <= set(paths)


def test_forecast_history_track_is_one_line_with_the_shortest_lead(client):
    """The chart draws a single forecast line, so the endpoint has to decide which
    forecast speaks for each moment. Where a 1 h and a 6 h forecast aim at the same
    target time, the 1 h one wins, and the lead grows as the short ones run out."""
    svc = main.STATE["svc"]
    now = pd.Timestamp.now(tz="UTC").floor("min")
    target = now - pd.Timedelta(minutes=20)
    svc.store.insert_predictions([
        {"generated_at": target - pd.Timedelta(hours=6), "target_time": target, "horizon_h": 6,
         "device_id": "TEST_001", "predicted_pm25": 90.0, "lower": 40.0, "upper": 140.0, "model_version": "test"},
        {"generated_at": target - pd.Timedelta(hours=1), "target_time": target, "horizon_h": 1,
         "device_id": "TEST_001", "predicted_pm25": 30.0, "lower": 20.0, "upper": 40.0, "model_version": "test"}])
    d = client.get("/forecast/history", params={"hours": 24, "ahead": 24}).json()

    times = [p["target_time"] for p in d["track"]]
    assert len(times) == len(set(times))            # one point per moment, never two
    assert times == sorted(times)
    chosen = next(p for p in d["track"] if pd.Timestamp(p["target_time"]) == target)
    assert chosen["horizon_h"] == 1 and chosen["predicted"] == 30.0

    # the line spans "now": scored on the left, still pending on the right
    assert any(p["observed"] is not None for p in d["track"])
    assert any(p["observed"] is None for p in d["track"])
    assert d["track_scores"]["n"] + d["track_scores"]["pending"] == len(d["track"])

    # leads only grow with distance ahead, which is what widens the interval
    ahead = [p for p in d["track"] if pd.Timestamp(p["target_time"]) > pd.Timestamp(d["generated_at"])]
    if len(ahead) > 1:
        assert ahead[-1]["lead_h"] >= ahead[0]["lead_h"]


def test_export_readings_is_csv_with_both_clocks(client):
    """An export is for working on the data elsewhere, so it carries the raw rows and
    says what the local time was: a column of UTC alone gets misread once the file is
    open in a spreadsheet and the timezone forgotten."""
    r = client.get("/export/readings.csv", params={"range": "1d"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    assert ".csv" in r.headers["content-disposition"]

    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert rows, "the fixture device has readings in the last day"
    head = rows[0]
    for c in ("device_id", "datetime", "datetime_kigali", "pm25", "pressure"):
        assert c in head
    utc = pd.Timestamp(head["datetime"])
    local = pd.Timestamp(head["datetime_kigali"]).tz_localize("Africa/Kigali")
    assert abs((utc - local).total_seconds()) < 1          # same instant, two clocks
    assert local.hour == (utc.tz_convert("Africa/Kigali")).hour

    assert client.get("/export/readings.csv", params={"range": "nonsense"}).status_code == 422
    assert client.get("/export/readings.csv", params={"range": "all"}).status_code == 200


def test_a_station_with_no_gps_forecasts_at_its_configured_position():
    """A fixed station indoors never gets a fix, so every row has latitude null.

    Without a configured position there is nowhere to forecast for and the service says so;
    with one it forecasts at the station. The position is a fallback, not a default — the
    readings are still asked first, which is why the mobile device's own tests are unaffected.
    """
    cache.clear()
    store = CsvStore(settings.csv_path, settings.local_state_dir)
    sim = DeviceSimulator("C4", "BLIND_001", seed=2)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    rows = []
    for k in range(140, 0, -1):
        r = sim.reading(now - timedelta(seconds=30 * k))
        if r is None:
            continue
        r["latitude"] = r["longitude"] = None
        rows.append(r)
    store.insert_readings(rows)
    svc = main.build_service(store)

    lat, lon = settings.device_lat, settings.device_lon
    try:
        settings.device_lat = settings.device_lon = None
        with pytest.raises(Exception) as blind:
            svc.forecast_all("BLIND_001")
        assert "GPS" in str(blind.value)

        cache.clear()
        settings.device_lat, settings.device_lon = -1.9581262, 30.0642276   # the lab
        out = svc.forecast_all("BLIND_001")
        assert out["location"]["corridor_id"] == "C4"
        assert out["location"]["dist_to_segment_m"] < 150
        assert len(out["forecasts"]) == 4
    finally:
        settings.device_lat, settings.device_lon = lat, lon
        cache.clear()


def test_a_filled_in_position_is_not_counted_as_a_gps_fix():
    """The station's rows carry a position it never measured, and health must say so.

    migrate_v6 writes the lab's location into rows whose GPS has no fix, and adds no
    column to the table. That makes the rows usable -- they validate, they snap to a
    segment -- which is the whole point, and also the trap: every position is now
    plausible, so gps_valid_rate reads 1.0 for a receiver that has never locked. The API
    tells a filled row from a fix by its coordinates being exactly the configured ones,
    so position_fix_rate still tells the truth.
    """
    lab = (-1.9581262, 30.0642276)
    saved = settings.device_id, settings.device_lat, settings.device_lon
    try:
        settings.device_id = "FILLED_001"
        settings.device_lat, settings.device_lon = lab
        cache.clear()
        store = CsvStore(settings.csv_path, settings.local_state_dir)
        sim = DeviceSimulator("C4", "FILLED_001", seed=3)
        now = datetime.now(timezone.utc).replace(microsecond=0)
        rows = []
        for k in range(140, 0, -1):
            r = sim.reading(now - timedelta(seconds=30 * k))
            if r is None:
                continue
            if k > 20:      # what the trigger leaves behind: the lab's position, nothing else
                r["latitude"], r["longitude"] = lab
            rows.append(r)  # the last 20 keep the simulator's own fix, as if the GPS locked
        store.insert_readings(rows)
        svc = main.build_service(store)

        health = svc.system_health("FILLED_001")
        assert health["gps_valid_rate"] > 0.95                  # usable
        assert 0 < health["position_fix_rate"] < 0.25           # measured: only the real fixes
        # the newest position is a real fix, and it takes priority over the lab
        status = svc.device_status("FILLED_001")
        assert status["position_source"] == "gps"
        assert (status["lat"], status["lon"]) != (round(lab[0], 6), round(lab[1], 6))

        # A station gone quiet is placed from its last stored reading, which was filled in.
        settings.device_id = "QUIET_001"
        quiet = DeviceSimulator("C4", "QUIET_001", seed=4)
        old = []
        for k in range(10, 0, -1):
            r = quiet.reading(now - timedelta(hours=5) - timedelta(seconds=30 * k))
            if r is not None:
                r["latitude"], r["longitude"] = lab
                old.append(r)
        store.insert_readings(old)
        cache.clear()
        gone = main.build_service(store).device_status("QUIET_001")
        assert gone["status"] == "offline"
        assert gone["position_source"] == "configured"
        settings.device_id = "FILLED_001"
        cache.clear()

        # the export is the table, and the table has no position_source column
        csv_text, _ = svc.export_readings("FILLED_001", "1d")
        assert "position_source" not in next(csv.DictReader(io.StringIO(csv_text)))

        # Without a configured position nothing can be told apart: "unknown", not "none".
        settings.device_lat = settings.device_lon = None
        cache.clear()
        assert main.build_service(store).system_health("FILLED_001")["position_fix_rate"] is None
    finally:
        settings.device_id, settings.device_lat, settings.device_lon = saved
        cache.clear()
