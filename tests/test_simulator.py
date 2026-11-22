from datetime import datetime, timedelta, timezone

import numpy as np

from aqml.data import GRID_S
from app.store import READING_COLUMNS
from scripts.live_simulator import DeviceSimulator


def _run(seed=3, n=240, corridor="C4"):
    sim = DeviceSimulator(corridor, "DEMO_001", seed=seed)
    t0 = datetime(2027, 1, 20, 8, 0, tzinfo=timezone.utc)
    taken = [sim.reading(t0 + timedelta(seconds=30 * i)) for i in range(n)]
    return sim, taken, [r for r in taken if r is not None]


def test_rows_match_the_table_and_stay_on_c4():
    sim, taken, rows = _run()                                                  # 2 hours
    assert set(rows[0]) == set(READING_COLUMNS)
    assert all(r["corridor"] == "C4" for r in rows)
    # 10-minute gas warm-up, counted over samples taken rather than delivered
    assert taken[0] is None or taken[0]["co"] is None
    warm = [r for r in rows if r["co"] is not None]
    assert warm, "gases should appear after the warm-up"
    pm = np.array([r["pm25"] for r in rows])
    assert 5 < np.median(pm) < 150 and (np.array([r["pm10"] for r in rows]) >= pm).all()
    lats = [r["latitude"] for r in rows if r["latitude"]]
    assert -1.99 < min(lats) and max(lats) < -1.94                             # Nyamirambo - Nyarugenge


def test_timestamps_are_unique_and_on_the_grid():
    _, _, rows = _run()
    stamps = [r["datetime"] for r in rows]
    assert len(set(stamps)) == len(stamps)                                     # the primary key holds
    secs = [datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() for s in stamps]
    assert all(s % GRID_S == 0 for s in secs)
    assert secs == sorted(secs)


def test_dead_zones_lose_readings_and_leave_a_gap():
    """The device does not buffer, so a sample taken with no coverage is simply absent --
    the same behaviour the training data has."""
    sim, taken, rows = _run(n=480)
    assert sim.dead_zones
    assert len(rows) < len(taken), "some samples should be lost to the dead zones"
    assert len(rows) > 0.5 * len(taken), "but most of them should still arrive"
