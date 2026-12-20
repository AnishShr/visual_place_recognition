"""Parse DJI per-frame SRT telemetry and label the flight's structure (legs, turns)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_BLOCK_SEP = re.compile(r"\n\s*\n")
_START = re.compile(r"(\d+):(\d+):(\d+),(\d+)\s*-->")
_KEY_VALUE = re.compile(r"([A-Za-z_]\w*)\s*:\s*(-?\d+(?:\.\d+)?)")
_CLOCK = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+")

# SRT key -> output column.
_NUMERIC = {
    "latitude": "lat",
    "longitude": "lon",
    "rel_alt": "rel_alt",
    "abs_alt": "abs_alt",
    "gb_yaw": "yaw",
    "gb_pitch": "pitch",
    "gb_roll": "roll",
    "focal_len": "focal_len",
    "dzoom_ratio": "dzoom_ratio",
}

# Flight-phase thresholds. On the survey legs the gimbal heading holds within a degree
# and speed sits near 15 m/s, so these separate legs from turns with a wide margin.
TURN_YAW_RATE_DPS = 5.0     # heading changing faster than this: turning
MIN_CRUISE_SPEED_MPS = 5.0  # slower than this: taking off, hovering or stopping
MIN_LEG_S = 20.0            # shorter straight runs are connectors between legs


def parse_srt(path: str | Path) -> dict[str, np.ndarray]:
    """Return one array per field, one entry per video frame (row i = frame i)."""
    text = Path(path).read_text(encoding="utf-8")
    rows: list[tuple] = []
    for n, block in enumerate(_BLOCK_SEP.split(text.strip()), start=1):
        start = _START.search(block)
        values = dict(_KEY_VALUE.findall(block))
        missing = [k for k in ("FrameCnt", *_NUMERIC) if k not in values]
        if start is None or missing:
            raise ValueError(f"SRT block {n}: missing {missing or 'start time'}")
        h, m, s, ms = map(int, start.groups())
        clock = _CLOCK.search(block)
        rows.append((
            int(values["FrameCnt"]) - 1,
            h * 3600 + m * 60 + s + ms / 1000,
            clock.group(0) if clock else "",
            *(float(values[k]) for k in _NUMERIC),
        ))

    columns = list(zip(*rows))
    tel = {
        "frame_idx": np.array(columns[0], dtype=int),
        "t_video": np.array(columns[1], dtype=float),
        "srt_clock": np.array(columns[2], dtype=object),
    }
    for i, name in enumerate(_NUMERIC.values(), start=3):
        tel[name] = np.array(columns[i], dtype=float)

    if not np.array_equal(tel["frame_idx"], np.arange(len(rows))):
        raise ValueError("SRT FrameCnt is not a contiguous 1..N sequence; cannot index frames by it")
    return tel


def wrap_deg(d: np.ndarray) -> np.ndarray:
    return (d + 180.0) % 360.0 - 180.0


def motion(t: np.ndarray, x: np.ndarray, y: np.ndarray, yaw_deg: np.ndarray,
           window_s: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Ground speed (m/s) and heading rate (deg/s) over a centred window.

    GPS updates at about 10 Hz while frames come at 30 Hz, so frame-to-frame
    differences are mostly zeros; a one-second window smooths that out.
    """
    n = len(t)
    half = max(1, int(round(window_s / np.median(np.diff(t)) / 2)))
    i = np.arange(n)
    i0, i1 = np.clip(i - half, 0, n - 1), np.clip(i + half, 0, n - 1)
    dt = t[i1] - t[i0]
    speed = np.hypot(x[i1] - x[i0], y[i1] - y[i0]) / dt
    yaw_rate = wrap_deg(yaw_deg[i1] - yaw_deg[i0]) / dt
    return speed, yaw_rate


def label_phases(t: np.ndarray, speed: np.ndarray, yaw_rate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Label each frame 'leg', 'connector' or 'turn', and number the legs 1..K in time order.

    Frames that are not on a leg get leg number 0.
    """
    straight = (np.abs(yaw_rate) <= TURN_YAW_RATE_DPS) & (speed >= MIN_CRUISE_SPEED_MPS)
    phase = np.where(straight, "connector", "turn").astype(object)
    leg = np.zeros(len(t), dtype=int)
    edges = np.flatnonzero(np.diff(np.r_[0, straight.astype(int), 0]))
    k = 0
    for s, e in zip(edges[::2], edges[1::2]):
        if t[e - 1] - t[s] >= MIN_LEG_S:
            k += 1
            leg[s:e] = k
            phase[s:e] = "leg"
    return phase, leg
