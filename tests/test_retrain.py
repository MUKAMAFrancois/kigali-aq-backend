"""Weekly retraining against the CSV store (synthetic MOBILE_001 data, Aug - 15 Nov 2026)."""
import json

from app.settings import settings
from scripts import retrain


def registry():
    f = settings.local_state_dir / "model_registry.json"
    return json.loads(f.read_text()) if f.exists() else []


def test_first_run_promotes_then_second_run_compares():
    assert retrain.main(["--now", "2026-11-11T02:00", "--quick", "--horizons", "1,24"]) == 0
    reg = registry()
    assert len(reg) == 1 and reg[0]["status"] == "production" and reg[0]["decision"] == "no production model yet"
    splits = reg[0]["metrics"]["splits"]          # chronological 70 / 15 / 15, up to the cutoff
    assert splits["train"]["to"] < splits["val"]["from"] <= splits["val"]["to"] < splits["test"]["from"]
    assert splits["test"]["to"] <= "2026-11-08"
    assert (settings.local_state_dir / "storage" / reg[0]["storage_path"] / "models" / "model_h1.joblib").exists()

    assert retrain.main(["--now", "2026-11-18T02:00", "--quick", "--horizons", "1,24"]) == 0
    reg = registry()
    assert len(reg) == 2
    new = reg[1]
    assert new["metrics"]["champion_version"] == reg[0]["model_version"]
    assert set(new["metrics"]["champion"]) == {"1", "24"}
    assert sum(r["status"] == "production" for r in reg) == 1
    assert new["status"] in ("production", "rejected")
    if new["status"] == "production":
        assert reg[0]["status"] == "archived"


def test_not_enough_data_keeps_production():
    before = registry()
    assert retrain.main(["--now", "2026-08-10T02:00", "--quick", "--horizons", "1"]) == 0
    assert registry() == before
