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
    datetime: str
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


class HistoryPoint(Open):
    target_time: str
    generated_at: str
    predicted: Optional[float]
    lower: Optional[float]
    upper: Optional[float]
    observed: Optional[float]      # null while the target time is still in the future
    error: Optional[float]
    horizon_h: int
    lead_h: Optional[float]        # hours between the forecast being made and its target


class HistorySeries(Open):
    horizon_h: int
    points: list[HistoryPoint]


class ForecastHistory(Open):
    device_id: str
    generated_at: str
    hours: float
    ahead_h: float
    bin: str
    observed: list[dict]
    track: list[HistoryPoint]      # one forecast per target time, shortest lead wins
    track_scores: dict
    series: list[HistorySeries]
    summary: list[dict]


class Diurnal(Open):
    corridors: dict


class Daily(Open):
    rows: list[dict]


class TopSegments(Open):
    segments: list[dict]


class SystemHealth(Open):
    """Reliability read off the data itself: the device reports no signal strength,
    queue depth or sensor flags any more, so completeness of the 30 s series is the
    evidence. Gaps longer than the idle threshold are excluded, because a long outage
    and the rider stopping are indistinguishable without a field log."""
    device_id: str
    freshness_s: Optional[float]
    completeness_pct: Optional[float] = None
    expected_rows: int = 0
    observed_rows: int = 0
    gap_count: int = 0
    missing_rows: int = 0
    longest_gap_s: Optional[float] = None
    completeness_series: list[dict]
    gps_valid_rate: Optional[float] = None
    # Share of rows whose position the device actually measured. Distinct from
    # gps_valid_rate, which asks whether the position is usable: a stationary device
    # filled in from its known location has a usable position on every row and a fix
    # on none. Null when the store predates the position_source column.
    position_fix_rate: Optional[float] = None
    flags_last_hour: dict
    api_version: str
    model_version: str
