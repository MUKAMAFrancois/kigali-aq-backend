"""All configuration comes from environment variables (.env locally, Render/GitHub secrets in the cloud)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _list(name: str, default: str) -> list[str]:
    return [x.strip() for x in os.getenv(name, default).split(",") if x.strip()]


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes")


def _coord(name: str) -> float | None:
    """A latitude or longitude from the environment, or None when it is not set.

    Unset and unparseable are deliberately the same answer. A typo here would
    otherwise crash the API at import, and a station whose position is missing is
    the condition this setting exists to handle -- the code downstream already
    copes with not knowing where the device is.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


@dataclass
class Settings:
    # data source: "supabase" (production) or "csv" (local development / tests)
    data_source: str = field(default_factory=lambda: os.getenv("DATA_SOURCE", "supabase"))
    supabase_url: str = field(default_factory=lambda: os.getenv("SUPABASE_URL", "").rstrip("/"))
    supabase_secret_key: str = field(default_factory=lambda: os.getenv("SUPABASE_SECRET_KEY", ""))
    supabase_publishable_key: str = field(default_factory=lambda: os.getenv("SUPABASE_PUBLISHABLE_KEY", ""))
    csv_path: Path = field(default_factory=lambda: Path(os.getenv("CSV_PATH", str(ROOT / "data" / "air_quality_readings.csv"))))
    local_state_dir: Path = field(default_factory=lambda: Path(os.getenv("LOCAL_STATE_DIR", str(ROOT / ".local_state"))))
    # devices
    device_id: str = field(default_factory=lambda: os.getenv("DEVICE_ID", "AQ_Station"))           # live device on the dashboard
    device_location_name: str = field(default_factory=lambda: os.getenv("DEVICE_LOCATION_NAME", ""))
    # Where the device sits, for a station that does not move. Used only when the readings
    # themselves carry no position: indoors the GPS never gets a fix, so latitude and
    # longitude arrive null and nothing downstream can place the device -- no segment, no
    # forecast, no map marker. The rows stay null, which is the truth about the sensor;
    # this is the deployment's known location, supplied separately.
    device_lat: float | None = field(default_factory=lambda: _coord("DEVICE_LAT"))
    device_lon: float | None = field(default_factory=lambda: _coord("DEVICE_LON"))
    history_device_ids: list[str] = field(default_factory=lambda: _list("HISTORY_DEVICE_IDS", "MOBILE_001"))
    train_device_ids: list[str] = field(default_factory=lambda: _list("TRAIN_DEVICE_IDS", "MOBILE_001"))
    history_days: int = field(default_factory=lambda: int(os.getenv("HISTORY_DAYS", "180")))
    # models
    model_source: str = field(default_factory=lambda: os.getenv("MODEL_SOURCE", "registry"))    # registry | local
    model_bucket: str = field(default_factory=lambda: os.getenv("MODEL_BUCKET", "models"))
    local_artifacts: Path = field(default_factory=lambda: Path(os.getenv("LOCAL_ARTIFACTS", str(ROOT / "artifacts"))))
    model_refresh_minutes: float = field(default_factory=lambda: float(os.getenv("MODEL_REFRESH_MINUTES", "15")))
    save_predictions: bool = field(default_factory=lambda: _bool("SAVE_PREDICTIONS", True))
    # web
    allowed_origins: list[str] = field(default_factory=lambda: _list("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:4173,https://kigali-aq-dashboard.vercel.app,https://kigali-aq-dashboard.netlify.app"))
    timezone: str = "Africa/Kigali"
    cache_seconds_forecast: int = 300
    cache_seconds_history: int = 600

    @property
    def geometry_file(self) -> Path:
        return ROOT / "artifacts" / "segments_geo.json"


settings = Settings()
