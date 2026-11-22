"""Response models: they document every endpoint in Swagger (/docs) and validate output."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict


class Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class Health(Open):
    status: str
    model_version: str
    supabase: str
    time: str


class ModelCard(Open):
    model_version: str
    trained_at_utc: Optional[str] = None
    horizons_h: list[int]
    observed_hours_local: Optional[list[int]] = None
    chosen: dict
    source: str
    loaded_at: str


class Location(Open):
    lat: Optional[float] = None
    lon: Optional[float] = None
    segment_id: Optional[str] = None
    corridor_id: Optional[str] = None
    corridor_name: Optional[str] = None
    dist_to_segment_m: Optional[float] = None
    location_name: Optional[str] = None


class DeviceStatus(Location):
    device_id: str
    status: str
    last_seen: str
    seconds_since: float


class Reading(Open):
    sampled_at: str
    pm25: Optional[float] = None
    pm10: Optional[float] = None


class Readings(Open):
    device_id: str
    readings: list[Reading]


class Segment(Open):
    segment_id: str
    corridor_id: str
    corridor_name: str
    seq: int
    coords: list[list[float]]
    observed_mean: Optional[float] = None
    observed_n: int


class Segments(Open):
    segments: list[Segment]


class Forecast(Open):
    horizon_h: int
    target_time: str
    predicted_pm25: Optional[float]
    lower: Optional[float] = None
    upper: Optional[float] = None
    aqi_category: str
    model: str
    in_observed_hours: bool
    note: str


class ForecastAll(Open):
    generated_at: str
    model_version: str
    input_age_min: Optional[float] = None
    location: Location
    forecasts: list[Forecast]


class SegmentForecast(Open):
    segment_id: str
    predicted_pm25: Optional[float]
    lower: Optional[float] = None
    upper: Optional[float] = None


class ForecastMap(Open):
    horizon_h: int
    generated_at: str
    target_time: str
    model_version: str
    in_observed_hours: bool
    note: str
    segments: list[SegmentForecast]


class MetricsModels(Open):
    models: list[dict]
    leave_one_corridor_out: list[dict]


class LivePair(Open):
    target_time: str
    horizon_h: int
    predicted: Optional[float]
    observed: Optional[float]


class MetricsLive(Open):
    device_id: str
    pairs: list[LivePair]
    summary: dict


class Diurnal(Open):
    corridors: dict


class Daily(Open):
    rows: list[dict]


class TopSegments(Open):
    segments: list[dict]


class SystemHealth(Open):
    device_id: str
    freshness_s: Optional[float]
    csq: Optional[int] = None
    csq_series: list[dict]
    queue_len: Optional[int] = None
    dropped_total: Optional[int] = None
    gps_fix_rate: Optional[float] = None
    flags_last_hour: dict
    api_version: str
    model_version: str
