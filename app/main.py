"""Kigali AQ API. Run locally:  uvicorn app.main:app --reload   ->  http://localhost:8000/docs"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import PlainTextResponse

from . import __version__
from . import schemas as S
from .model_store import ModelStore, ModelUnavailable
from .services import ApiService, NotFound
from .settings import settings
from .store import make_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("aq.api")
STATE: dict = {}


def build_service(store=None) -> ApiService:
    store = store or make_store(settings)
    models = ModelStore(settings, store)
    models.load()
    geometry = json.loads(settings.geometry_file.read_text())["segments"]
    return ApiService(settings, store, models, geometry)


async def _refresh_models():
    while True:
        await asyncio.sleep(settings.model_refresh_minutes * 60)
        try:
            await asyncio.to_thread(STATE["svc"].models.load)
        except Exception as e:
            log.warning("model refresh failed: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE.setdefault("svc", build_service())
    task = asyncio.create_task(_refresh_models()) if settings.model_source == "registry" else None
    yield
    if task:
        task.cancel()


app = FastAPI(
    title="Kigali AQ API",
    version=__version__,
    description="PM2.5 readings, road-level history and 1/6/12/24 h forecasts for Kigali's mobile "
                "air-quality monitoring system. All times are ISO 8601 UTC.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins, allow_methods=["GET"], allow_headers=["*"])
app.add_middleware(GZipMiddleware, minimum_size=1000)

HORIZONS = (1, 6, 12, 24)


def svc() -> ApiService:
    return STATE["svc"]


async def run(fn, *args):
    """Run blocking work (database calls, model inference) off the event loop; map errors."""
    try:
        return await asyncio.to_thread(fn, *args)
    except NotFound as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ModelUnavailable as e:
        raise HTTPException(status_code=503, detail=f"model unavailable: {e}")
    except Exception as e:
        log.exception("request failed")
        raise HTTPException(status_code=503, detail=f"service unavailable: {e}")


@app.get("/", include_in_schema=False)
async def root():
    return {"service": "Kigali AQ API", "docs": "/docs", "version": __version__}


@app.get("/health", response_model=S.Health, tags=["system"])
async def health():
    """Always answers (also when the database or the model is unavailable)."""
    return await asyncio.to_thread(svc().health)


@app.get("/model", response_model=S.ModelCard, tags=["model"])
async def model():
    return await run(svc().model_card)


@app.get("/device/status", response_model=S.DeviceStatus, tags=["device"])
async def device_status(device_id: str = Query(default=settings.device_id)):
    return await run(svc().device_status, device_id)


@app.get("/readings/latest", response_model=S.Readings, tags=["device"])
async def readings_latest(device_id: str = Query(default=settings.device_id), minutes: int = Query(60, ge=1, le=1440)):
    return await run(svc().latest_readings, device_id, minutes)


@app.get("/segments", response_model=S.Segments, tags=["map"])
async def segments():
    return await run(svc().segments)


@app.get("/forecast/all", response_model=S.ForecastAll, tags=["forecast"])
async def forecast_all(device_id: str = Query(default=settings.device_id),
                       lat: float | None = Query(None, ge=-90, le=90), lon: float | None = Query(None, ge=-180, le=180)):
    if (lat is None) != (lon is None):
        raise HTTPException(422, "give both lat and lon, or neither")
    return await run(svc().forecast_all, device_id, lat, lon)


@app.get("/forecast/map", response_model=S.ForecastMap, tags=["forecast", "map"])
async def forecast_map(horizon: int = Query(1, description="1, 6, 12 or 24 (hours ahead)"),
                       device_id: str = Query(default=settings.device_id)):
    if horizon not in HORIZONS:
        raise HTTPException(422, f"horizon must be one of {list(HORIZONS)}")
    return await run(svc().forecast_map, horizon, device_id)


@app.get("/metrics/models", response_model=S.MetricsModels, tags=["model"])
async def metrics_models():
    return await run(svc().metrics_models)


@app.get("/metrics/live", response_model=S.MetricsLive, tags=["model"])
async def metrics_live(device_id: str = Query(default=settings.device_id), hours: int = Query(24, ge=1, le=168)):
    return await run(svc().metrics_live, device_id, hours)


@app.get("/forecast/history", response_model=S.ForecastHistory, tags=["forecast", "model"])
async def forecast_history(device_id: str = Query(default=settings.device_id),
                           hours: float = Query(24, gt=0, le=168),
                           ahead: float = Query(24, ge=0, le=72)):
    return await run(svc().forecast_history, device_id, hours, ahead)


@app.get("/export/readings.csv", tags=["history"], response_class=PlainTextResponse,
         responses={200: {"content": {"text/csv": {}}, "description": "Readings as CSV"}})
async def export_readings(device_id: str = Query(default=settings.device_id),
                          range: str = Query("1d", pattern="^(1d|1w|1m|all)$")):
    """Readings as a CSV download, raw rather than quality-controlled.

    Not cached: an export is asked for when someone wants the data as it is right
    now, and serving them a copy from ten minutes ago would be the one thing they
    did not ask for.
    """
    csv, name = await run(svc().export_readings, device_id, range)
    return PlainTextResponse(csv, media_type="text/csv; charset=utf-8",
                             headers={"Content-Disposition": f'attachment; filename="{name}"',
                                      # the browser reads the filename off the response, so it
                                      # must survive CORS to a dashboard on another origin
                                      "Access-Control-Expose-Headers": "Content-Disposition"})


@app.get("/profiles/diurnal", response_model=S.Diurnal, tags=["history"])
async def profiles_diurnal():
    return await run(svc().diurnal)


@app.get("/history/daily", response_model=S.Daily, tags=["history"])
async def history_daily():
    return await run(svc().daily)


@app.get("/history/top-segments", response_model=S.TopSegments, tags=["history"])
async def history_top(limit: int = Query(10, ge=1, le=100)):
    return await run(svc().top_segments, limit)


@app.get("/health/system", response_model=S.SystemHealth, tags=["system"])
async def health_system(device_id: str = Query(default=settings.device_id)):
    return await run(svc().system_health, device_id)
