"""Local metric coordinates and the camera's ground footprint."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# WGS84 ellipsoid.
_A = 6_378_137.0
_E2 = 6.694_379_990_14e-3

# Assumed camera: Mavic 3-class wide camera, 24 mm equivalent, 84 deg diagonal FOV on a
# 4:3 sensor, with 16:9 video cropped from the full sensor width. Not stated in the SRT:
# confirm by overlaying a frame's footprint on the satellite mosaic.
DIAGONAL_FOV_DEG = 84.0
SENSOR_ASPECT = 4 / 3
VIDEO_ASPECT = 16 / 9


@dataclass(frozen=True)
class LocalFrame:
    """East/north metres on a plane tangent at (lat0, lon0).

    Uses the ellipsoid's meridian and prime-vertical radii at lat0, which is accurate
    to well under a metre over the few kilometres this project covers.
    """

    lat0: float
    lon0: float

    @property
    def _radii(self) -> tuple[float, float]:
        s2 = math.sin(math.radians(self.lat0)) ** 2
        w = math.sqrt(1 - _E2 * s2)
        meridian = _A * (1 - _E2) / w**3
        prime_vertical = _A / w
        return meridian, prime_vertical * math.cos(math.radians(self.lat0))

    def to_xy(self, lat, lon) -> tuple[np.ndarray, np.ndarray]:
        north_r, east_r = self._radii
        x = np.radians(np.asarray(lon) - self.lon0) * east_r
        y = np.radians(np.asarray(lat) - self.lat0) * north_r
        return x, y

    def to_latlon(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        north_r, east_r = self._radii
        lat = self.lat0 + np.degrees(np.asarray(y) / north_r)
        lon = self.lon0 + np.degrees(np.asarray(x) / east_r)
        return lat, lon


def footprint_size_m(height_m: float) -> tuple[float, float]:
    """Ground width and height (metres) of a nadir video frame taken from height_m."""
    half_diag = math.tan(math.radians(DIAGONAL_FOV_DEG) / 2)
    half_width = half_diag * SENSOR_ASPECT / math.hypot(SENSOR_ASPECT, 1)
    width = 2 * height_m * half_width
    return width, width / VIDEO_ASPECT


def footprint_corners(x: float, y: float, yaw_deg: float, width_m: float, height_m: float) -> np.ndarray:
    """Corners (4x2, east/north metres) of a nadir frame centred at (x, y).

    yaw_deg is the gimbal heading, clockwise from north; the top of the image faces
    that way. Order: top-left, top-right, bottom-right, bottom-left.
    """
    psi = math.radians(yaw_deg)
    up = np.array([math.sin(psi), math.cos(psi)])
    right = np.array([math.cos(psi), -math.sin(psi)])
    centre = np.array([x, y])
    hw, hh = width_m / 2, height_m / 2
    return np.stack([
        centre + hh * up - hw * right,
        centre + hh * up + hw * right,
        centre - hh * up + hw * right,
        centre - hh * up - hw * right,
    ])
