"""Put a drone frame on the same footing as a satellite tile: north-up, same metres per pixel."""
from __future__ import annotations

import cv2
import numpy as np


def query_north_up(img: np.ndarray, yaw_deg: float, footprint_width_m: float,
                   out_m: float, out_px: int, rotate: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Resample a nadir frame onto an out_px square canvas covering out_m metres.

    The frame is scaled to the canvas's metres per pixel and, if rotate is set, turned so
    that north is up (the top of the raw frame faces yaw_deg, clockwise from north).
    Returns the canvas and a boolean mask of pixels that came from the frame (not padding).
    """
    scale = (footprint_width_m / img.shape[1]) / (out_m / out_px)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    # OpenCV's positive angle is counter-clockwise on screen. Turning the frame
    # counter-clockwise by -yaw brings the direction it was facing to its true bearing.
    m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -yaw_deg if rotate else 0.0, 1.0)
    m[:, 2] += ((out_px - 1) / 2 - (w - 1) / 2, (out_px - 1) / 2 - (h - 1) / 2)
    canvas = cv2.warpAffine(small, m, (out_px, out_px), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpAffine(np.full((h, w), 255, np.uint8), m, (out_px, out_px), flags=cv2.INTER_NEAREST) > 0
    return canvas, mask
