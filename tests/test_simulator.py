from datetime import datetime, timedelta, timezone

import numpy as np

from app.store import READING_COLUMNS
from scripts.live_simulator import DeviceSimulator


def test_rows_match_the_table_and_stay_on_c4():
    sim = DeviceSimulator("C4", "DEMO_001", seed=3)
    t0 = datetime(2027, 1, 20, 8, 0, tzinfo=timezone.utc)
    rows = [sim.reading(t0 + timedelta(seconds=30 * i)) for i in range(240)]       # 2 hours
    assert set(rows[0]) <= set(READING_COLUMNS)
    assert [r["seq"] for r in rows] == list(range(1, 241))
    assert all(r["co_ppm"] is None for r in rows[:19]) and rows[25]["co_ppm"] is not None   # 10-min warm-up
    pm = np.array([r["pm25"] for r in rows])
    assert 5 < np.median(pm) < 150 and (np.array([r["pm10"] for r in rows]) >= pm).all()
    lats = [r["lat"] for r in rows if r["lat"]]
    assert -1.99 < min(lats) and max(lats) < -1.94                                # Nyamirambo - Nyarugenge
