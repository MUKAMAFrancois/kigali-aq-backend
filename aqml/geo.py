"""Road segments: snap readings to the nearest 250 m segment and build place features for
any coordinates (so the model can forecast anywhere, e.g. at a presentation venue)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

EARTH_R = 6_371_008.8


class SegmentIndex:
    def __init__(self, segments: pd.DataFrame):
        self.seg = segments.reset_index(drop=True)
        self.tree = BallTree(np.radians(self.seg[["mid_lat", "mid_lon"]].to_numpy()), metric="haversine")
        self.corridors = sorted(self.seg["corridor_id"].unique())

    def bbox(self, margin_deg: float = 0.05) -> tuple[float, float, float, float]:
        """Study-area box around the corridors: lat_min, lat_max, lon_min, lon_max.

        Derived from the segment centres rather than hard-coded, so it follows the
        corridors if they change. It is not doing the routing work -- `snap_readings`
        already rejects anything more than `snap_max_m` from a segment centre -- it
        exists to keep a corrupted coordinate out of the GPS-jump check and the
        health statistics, so the margin can be generous.
        """
        lat, lon = self.seg["mid_lat"], self.seg["mid_lon"]
        return (float(lat.min()) - margin_deg, float(lat.max()) + margin_deg,
                float(lon.min()) - margin_deg, float(lon.max()) + margin_deg)

    def nearest(self, lat, lon) -> tuple[np.ndarray, np.ndarray]:
        """Index of the nearest segment centre and the distance to it (metres)."""
        pts = np.radians(np.column_stack([np.asarray(lat, float), np.asarray(lon, float)]))
        d, i = self.tree.query(pts, k=1)
        return i[:, 0], d[:, 0] * EARTH_R

    def place_features(self, lat, lon) -> pd.DataFrame:
        i, d = self.nearest(lat, lon)
        s = self.seg.iloc[i].reset_index(drop=True)
        out = pd.DataFrame({
            "segment_id": s["segment_id"], "corridor_id": s["corridor_id"],
            "seg_pos": s["seg_pos"], "seg_lat": s["mid_lat"], "seg_lon": s["mid_lon"],
            "dist_to_segment_m": d,
        })
        for c in self.corridors:
            out[f"corridor_{c}"] = (out["corridor_id"] == c).astype(int)
        return out


def snap_readings(df: pd.DataFrame, index: SegmentIndex, max_m: float) -> pd.DataFrame:
    """Adds segment_id / corridor_id / dist_to_segment_m / on_route to GPS-valid readings."""
    df = df.copy()
    df["segment_id"] = pd.NA
    df["corridor_id"] = pd.NA
    df["dist_to_segment_m"] = np.nan
    ok = df["gps_valid"]
    if ok.any():
        i, d = index.nearest(df.loc[ok, "latitude"], df.loc[ok, "longitude"])
        df.loc[ok, "segment_id"] = index.seg["segment_id"].to_numpy()[i]
        df.loc[ok, "corridor_id"] = index.seg["corridor_id"].to_numpy()[i]
        df.loc[ok, "dist_to_segment_m"] = d
    df["on_route"] = ok & (df["dist_to_segment_m"] <= max_m)
    return df
