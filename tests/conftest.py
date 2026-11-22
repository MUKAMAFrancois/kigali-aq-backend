import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STATE = tempfile.mkdtemp(prefix="aq-test-state-")
# configure BEFORE the app is imported: local CSV store, bundled model, generous history window
os.environ.update({
    "DATA_SOURCE": "csv", "CSV_PATH": str(ROOT / "data" / "air_quality_readings.csv"), "LOCAL_STATE_DIR": STATE,
    "MODEL_SOURCE": "local", "HISTORY_DAYS": "3000", "DEVICE_ID": "DEMO_001", "TRAIN_DEVICE_IDS": "MOBILE_001",
    "HISTORY_DEVICE_IDS": "MOBILE_001", "SAVE_PREDICTIONS": "true",
})
