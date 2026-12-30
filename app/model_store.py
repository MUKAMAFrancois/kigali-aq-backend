"""Which model the API serves. Production = the registry row with status 'production'
(files in the Supabase 'models' bucket); if there is none yet, or MODEL_SOURCE=local, the
model bundled in ./artifacts is used. A background check swaps in a newly promoted model
without restarting the API."""
from __future__ import annotations

import json
import logging
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from aqml.export import model_files
from aqml.predict import Forecaster

log = logging.getLogger("aq.models")
MODEL_FILES = ["model_card.json", "encodings.json", "metrics.json", "segments.csv"]


@dataclass
class LoadedModel:
    forecaster: Forecaster
    version: str
    source: str            # "registry" or "bundled"
    metrics: dict
    loaded_at: str


def load_dir(path: Path, source: str) -> LoadedModel:
    fc = Forecaster.load(path)
    metrics = json.loads((path / "metrics.json").read_text()) if (path / "metrics.json").exists() else {}
    return LoadedModel(fc, fc.card["model_version"], source, metrics, datetime.now(timezone.utc).isoformat())


def download_version(store, storage_path: str, horizons, dest_root: Path) -> Path:
    dest = dest_root / storage_path.strip("/").replace("/", "_")
    if (dest / ".complete").exists():
        return dest
    for f in MODEL_FILES:
        store.download_file(f"{storage_path}/{f}", dest / f)
    card = json.loads((dest / "model_card.json").read_text())
    for f in model_files(card):
        store.download_file(f"{storage_path}/{f}", dest / f)
    (dest / ".complete").write_text("ok")
    return dest


class ModelStore:
    def __init__(self, settings, store):
        self.s, self.store = settings, store
        self.current: LoadedModel | None = None
        self.cache_root = Path(tempfile.gettempdir()) / "aq-models"
        self._lock = threading.Lock()
        self.error: str | None = None

    def _from_registry(self) -> LoadedModel | None:
        row = self.store.registry_production()
        if not row:
            return None
        if self.current and self.current.version == row["model_version"]:
            return self.current
        horizons = (row.get("metrics") or {}).get("horizons_h") or [1, 6, 12, 24]
        path = download_version(self.store, row["storage_path"], horizons, self.cache_root)
        return load_dir(path, "registry")

    def load(self) -> LoadedModel:
        m = None
        if self.s.model_source == "registry":
            try:
                m = self._from_registry()
            except Exception as e:                       # registry unreachable: keep serving
                log.warning("registry model not loaded (%s); using bundled model", e)
        if m is None:
            if self.current and self.current.source == "bundled":
                m = self.current
            else:
                try:
                    m = load_dir(self.s.local_artifacts, "bundled")
                except Exception as e:                   # keep the API up; forecasts report the problem
                    self.error = f"no usable model: {type(e).__name__}: {e}"
                    log.error(self.error)
                    return self.current
        self.error = None
        with self._lock:
            if self.current is None or m.version != self.current.version:
                log.info("serving model %s (%s)", m.version, m.source)
            self.current = m
        return m

    def get(self) -> LoadedModel:
        m = self.current or self.load()
        if m is None:
            raise ModelUnavailable(self.error or "no model loaded")
        return m


class ModelUnavailable(Exception):
    pass
