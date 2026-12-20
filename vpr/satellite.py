"""Esri World Imagery through Wayback: find captures, download tiles, stitch, crop by metres."""
from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CONFIG_URL = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
USER_AGENT = "vpr-takehome/0.1"
ATTRIBUTION = "Esri World Imagery (Wayback): Esri, Maxar, Earthstar Geographics, and the GIS User Community"
TILE_PX = 256
_EQUATOR_M = 2 * math.pi * 6_378_137.0


def _get(url: str, timeout: float = 30, retries: int = 3) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _cached(path: Path, url: str) -> bytes:
    if path.exists():
        return path.read_bytes()
    data = _get(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _num(s) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


# --- Wayback releases and capture metadata ---------------------------------------------

@dataclass(frozen=True)
class Release:
    num: int
    date: str  # when Esri published this version of the basemap, not when the imagery was taken
    tile_url: str
    metadata_url: str


@dataclass(frozen=True)
class Capture:
    date: str  # when the imagery under a point was taken, YYYY-MM-DD ('' if unknown)
    resolution_m: float
    accuracy_m: float
    sensor: str
    provider: str


def wayback_releases(cache_dir: Path) -> list[Release]:
    cfg = json.loads(_cached(cache_dir / "waybackconfig.json", CONFIG_URL))
    out = []
    for num, item in cfg.items():
        m = re.search(r"\d{4}-\d{2}-\d{2}", item.get("itemTitle", ""))
        if m:
            out.append(Release(int(num), m.group(0), item["itemURL"], item["metadataLayerUrl"]))
    return sorted(out, key=lambda r: r.date)


def capture_at(release: Release, lat: float, lon: float, cache_dir: Path) -> Capture | None:
    """Capture metadata of the finest imagery layer under (lat, lon) in this release."""
    query = urllib.parse.urlencode({
        "geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "sr": 4326,
        "layers": "all", "tolerance": 0, "returnGeometry": "false", "f": "json",
        "mapExtent": f"{lon - 0.01},{lat - 0.01},{lon + 0.01},{lat + 0.01}", "imageDisplay": "100,100,96",
    })
    path = cache_dir / "metadata" / f"{release.num}_{lat:.5f}_{lon:.5f}.json"
    data = json.loads(_cached(path, f"{release.metadata_url}/identify?{query}"))
    results = sorted(data.get("results", []), key=lambda r: r["layerId"])
    if not results:
        return None
    a = results[0]["attributes"]
    d = str(a.get("SRC_DATE", ""))
    date = f"{d[:4]}-{d[4:6]}-{d[6:8]}" if d.isdigit() and len(d) == 8 else ""
    return Capture(date, _num(a.get("SRC_RES")), _num(a.get("SRC_ACC")),
                   str(a.get("SRC_DESC", "")), str(a.get("NICE_DESC", "")))


# --- Web Mercator ------------------------------------------------------------------------

def lonlat_to_pixel(lon, lat, zoom: int) -> tuple[np.ndarray, np.ndarray]:
    """Global Web Mercator pixel coordinates (continuous; pixel i spans [i, i+1))."""
    n = TILE_PX * 2**zoom
    lat_r = np.radians(np.asarray(lat, dtype=float))
    px = (np.asarray(lon, dtype=float) + 180.0) / 360.0 * n
    py = (1.0 - np.log(np.tan(lat_r) + 1.0 / np.cos(lat_r)) / math.pi) / 2.0 * n
    return px, py


def pixel_to_lonlat(px, py, zoom: int) -> tuple[np.ndarray, np.ndarray]:
    n = TILE_PX * 2**zoom
    lon = np.asarray(px, dtype=float) / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1.0 - 2.0 * np.asarray(py, dtype=float) / n))))
    return lon, lat


def metres_per_pixel(lat: float, zoom: int) -> float:
    """Ground size of one Web Mercator pixel at this latitude (same in x and y)."""
    return _EQUATOR_M * math.cos(math.radians(lat)) / (TILE_PX * 2**zoom)


# --- Mosaic ------------------------------------------------------------------------------

@dataclass
class Mosaic:
    image: np.ndarray  # BGR, north-up
    zoom: int
    origin_px: tuple[int, int]  # global pixel coordinates of the image's top-left corner

    def to_image_xy(self, lat, lon) -> tuple[np.ndarray, np.ndarray]:
        """Continuous image coordinates (pixel (0, 0) spans [0, 1) x [0, 1))."""
        px, py = lonlat_to_pixel(lon, lat, self.zoom)
        return px - self.origin_px[0], py - self.origin_px[1]

    def crop(self, lat: float, lon: float, size_m: float, out_px: int) -> np.ndarray:
        """North-up square of size_m metres centred on (lat, lon), resampled to out_px."""
        x, y = self.to_image_xy(lat, lon)
        side = int(round(size_m / metres_per_pixel(lat, self.zoom)))
        # getRectSubPix puts pixel centres at integer coordinates, hence the -0.5.
        patch = cv2.getRectSubPix(self.image, (side, side), (float(x) - 0.5, float(y) - 0.5))
        return cv2.resize(patch, (out_px, out_px), interpolation=cv2.INTER_AREA)

    def save(self, path: Path, **extra) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), self.image)
        meta = {"zoom": self.zoom, "origin_px": list(self.origin_px), **extra}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: Path) -> "Mosaic":
        meta = json.loads(path.with_suffix(".json").read_text())
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        return cls(image, meta["zoom"], tuple(meta["origin_px"]))


def download_mosaic(release: Release, west: float, south: float, east: float, north: float,
                    zoom: int, cache_dir: Path, workers: int = 4) -> Mosaic:
    """Fetch every tile touching the box (cached on disk) and stitch them."""
    x0, y0 = (int(v) // TILE_PX for v in lonlat_to_pixel(west, north, zoom))
    x1, y1 = (int(v) // TILE_PX for v in lonlat_to_pixel(east, south, zoom))
    tiles = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]

    def fetch(xy: tuple[int, int]) -> np.ndarray:
        x, y = xy
        path = cache_dir / "tiles" / str(release.num) / str(zoom) / str(y) / f"{x}.tile"
        data = _cached(path, release.tile_url.format(level=zoom, row=y, col=x))
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (TILE_PX, TILE_PX):
            path.unlink(missing_ok=True)
            raise ValueError(f"tile {zoom}/{y}/{x}: not a {TILE_PX}px image")
        return img

    with ThreadPoolExecutor(workers) as pool:
        images = list(pool.map(fetch, tiles))

    canvas = np.zeros(((y1 - y0 + 1) * TILE_PX, (x1 - x0 + 1) * TILE_PX, 3), np.uint8)
    for (x, y), img in zip(tiles, images):
        r, c = (y - y0) * TILE_PX, (x - x0) * TILE_PX
        canvas[r:r + TILE_PX, c:c + TILE_PX] = img
    return Mosaic(canvas, zoom, (x0 * TILE_PX, y0 * TILE_PX))
