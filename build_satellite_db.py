"""Step 2: build the satellite database.

1. List the imagery captures that Esri Wayback has served over the flight centre, and pick
   the one taken closest to the flight date.
2. Download that release's zoom-18 tiles over the flight area plus a distractor margin.
3. Define the database as a grid of north-up square tiles (virtual crops of the mosaic).
4. Draw an overview map and an alignment check (drone frames vs satellite at their GPS).

Bulky files go to --data (git-ignored); small results go to --out.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from vpr import geo, imaging, satellite

INK, INK2, LEG, OTHER, FOOTPRINT = "#191919", "#666666", "#257de0", "#8c8c8c", "#ffffff"


def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def col(rows: list[dict], key: str, dtype=float) -> np.ndarray:
    return np.array([dtype(r[key]) for r in rows])


def choose_capture(releases, lat, lon, flight: date, since: str, cache: Path):
    """Return (chosen release, its capture, one row per release since `since`)."""
    rows, best = [], None
    for rel in (r for r in releases if r.date >= since):
        cap = satellite.capture_at(rel, lat, lon, cache)
        if cap is None or not cap.date:
            continue
        gap = (date.fromisoformat(cap.date) - flight).days
        rows.append({"release": rel.num, "release_date": rel.date, "capture_date": cap.date,
                     "days_from_flight": gap, "resolution_m": cap.resolution_m,
                     "accuracy_m": cap.accuracy_m, "sensor": cap.sensor, "provider": cap.provider})
        # Closest capture wins; among releases serving the same capture, the earliest.
        if best is None or abs(gap) < abs(best[2]):
            best = (rel, cap, gap)
    if best is None:
        raise SystemExit("no Wayback release with capture metadata at the flight centre")
    return best[0], best[1], rows


def plot_overview(path: Path, mosaic: satellite.Mosaic, frame: geo.LocalFrame, tel: list[dict],
                  queries: list[dict], centres_box, flown_box) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = mosaic.image.shape[:2]
    lon_l, lat_t = satellite.pixel_to_lonlat(mosaic.origin_px[0], mosaic.origin_px[1], mosaic.zoom)
    lon_r, lat_b = satellite.pixel_to_lonlat(mosaic.origin_px[0] + w, mosaic.origin_px[1] + h, mosaic.zoom)
    (xl, xr), (yt, yb) = frame.to_xy([lat_t, lat_b], [lon_l, lon_r])  # y is north: top > bottom
    small = cv2.resize(mosaic.image, (w // 3, h // 3), interpolation=cv2.INTER_AREA)[:, :, ::-1]

    fig, ax = plt.subplots(figsize=(10, 10), dpi=130)
    ax.imshow(small, extent=[xl, xr, yb, yt])
    x, y, leg = col(tel, "x_m"), col(tel, "y_m"), col(tel, "leg", int)
    for i in range(0, len(queries), 20):
        q = queries[i]
        fw, fh = geo.footprint_size_m(float(q["rel_alt"]))
        c = geo.footprint_corners(float(q["x_m"]), float(q["y_m"]), float(q["yaw"]), fw, fh)
        ring = np.vstack([c, c[:1]])
        ax.plot(ring[:, 0], ring[:, 1], color=FOOTPRINT, lw=0.8, alpha=0.8,
                label="frame footprint, every 20 s" if i == 0 else None)
    ax.plot(np.ma.masked_where(leg > 0, x), y, color=OTHER, lw=2, label="turn / connector")
    ax.plot(np.ma.masked_where(leg == 0, x), y, color=LEG, lw=2, label="survey leg")
    for (x0, y0, x1, y1), style, label in ((flown_box, "-", "area seen by the drone"),
                                            (centres_box, "--", "database tile centres")):
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], style, color="#f2a600", lw=1.6, label=label)
    ax.set_xlim(xl, xr)
    ax.set_ylim(yb, yt)
    ax.set_xlabel("east (m)", color=INK2)
    ax.set_ylabel("north (m)", color=INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_title("Satellite database area: Esri Wayback imagery with the flight overlaid",
                 color=INK, fontsize=11, loc="left")
    leg_ = ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    for t in leg_.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_alignment(path: Path, mosaic: satellite.Mosaic, queries: list[dict], tile_m: float, tile_px: int) -> None:
    """Per checked frame: the frame north-up at tile scale, the satellite tile at its GPS, a blend."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = []
    for k in sorted({int(q["leg"]) for q in queries} - {0}):
        on_leg = [q for q in queries if int(q["leg"]) == k]
        picks.append(on_leg[len(on_leg) // 2])

    fig, axes = plt.subplots(len(picks), 3, figsize=(10, 3.4 * len(picks)), dpi=110)
    for row, q in zip(axes, picks):
        img = cv2.imread(q["image"], cv2.IMREAD_COLOR)
        fw, _ = geo.footprint_size_m(float(q["rel_alt"]))
        warped, mask = imaging.query_north_up(img, float(q["yaw"]), fw, tile_m, tile_px)
        sat = mosaic.crop(float(q["lat"]), float(q["lon"]), tile_m, tile_px)
        blend = sat.copy()
        blend[mask] = (0.5 * warped[mask] + 0.5 * sat[mask]).astype(np.uint8)
        titles = (f"query {q['query_id']} (leg {q['leg']}, t={float(q['t_video']):.0f} s, yaw {float(q['yaw']):.0f}°)",
                  "satellite at GPS", "50/50 blend")
        for ax, im, t in zip(row, (warped, sat, blend), titles):
            ax.imshow(im[:, :, ::-1])
            ax.plot((tile_px - 1) / 2, (tile_px - 1) / 2, "+", color="#ffffff", ms=12, mew=1.5)
            ax.set_title(t, fontsize=8, color=INK)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"Alignment check: north-up, {tile_m:.0f} m tiles; + marks the GPS position",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", type=Path, default=Path("outputs/queries"))
    ap.add_argument("--out", type=Path, default=Path("outputs/satellite"))
    ap.add_argument("--data", type=Path, default=Path("data/satellite"))
    ap.add_argument("--zoom", type=int, default=18, help="18 is the finest native level here")
    ap.add_argument("--margin-m", type=float, default=500.0, help="distractor ring around the flown area")
    ap.add_argument("--tile-m", type=float, default=330.0, help="tile side, metres")
    ap.add_argument("--tile-px", type=int, default=560, help="tile side, pixels (multiple of 14)")
    ap.add_argument("--stride-m", type=float, default=35.0, help="spacing of tile centres, metres")
    ap.add_argument("--since", default="2022-01-01", help="ignore Wayback releases before this date")
    ap.add_argument("--release", type=int, help="force a Wayback release number")
    args = ap.parse_args()

    meta_q = json.loads((args.queries / "meta.json").read_text())
    frame = geo.LocalFrame(**meta_q["origin"])
    tel = read_csv(args.queries / "telemetry.csv")
    queries = read_csv(args.queries / "queries.csv")
    flight = date.fromisoformat(tel[0]["srt_clock"][:10])
    cache = args.data / "cache"

    # 1. Imagery choice.
    releases = satellite.wayback_releases(cache)
    rel, cap, capture_rows = choose_capture(releases, frame.lat0, frame.lon0, flight, args.since, cache)
    if args.release is not None:
        rel = next(r for r in releases if r.num == args.release)
        cap = satellite.capture_at(rel, frame.lat0, frame.lon0, cache)
        if cap is None or not cap.date:
            raise SystemExit(f"release {args.release} has no capture metadata at the flight centre")
    write_csv(args.out / "captures.csv", capture_rows)

    # 2. Areas, in local metres: what the drone saw, where tile centres go, what to download.
    x, y = col(tel, "x_m"), col(tel, "y_m")
    fw, fh = geo.footprint_size_m(float(np.median(col(tel, "rel_alt"))))
    half_diag = math.hypot(fw, fh) / 2
    flown = (x.min() - half_diag, y.min() - half_diag, x.max() + half_diag, y.max() + half_diag)
    centres = (flown[0] - args.margin_m, flown[1] - args.margin_m, flown[2] + args.margin_m, flown[3] + args.margin_m)
    pad = args.tile_m / 2 + 50  # every tile, plus slack, lies inside the mosaic
    lat_s, lon_w = frame.to_latlon(centres[0] - pad, centres[1] - pad)
    lat_n, lon_e = frame.to_latlon(centres[2] + pad, centres[3] + pad)

    # Capture metadata across the area for the chosen release (a release can mix captures).
    coverage = []
    for fy in np.linspace(0, 1, 5):
        for fx in np.linspace(0, 1, 5):
            la, lo = frame.to_latlon(centres[0] + fx * (centres[2] - centres[0]),
                                     centres[1] + fy * (centres[3] - centres[1]))
            c = satellite.capture_at(rel, float(la), float(lo), cache)
            coverage.append({"lat": f"{float(la):.6f}", "lon": f"{float(lo):.6f}",
                             "capture_date": c.date if c else "", "resolution_m": c.resolution_m if c else "",
                             "accuracy_m": c.accuracy_m if c else "", "sensor": c.sensor if c else ""})
    write_csv(args.out / "coverage.csv", coverage)

    mosaic = satellite.download_mosaic(rel, float(lon_w), float(lat_s), float(lon_e), float(lat_n),
                                       args.zoom, cache)
    mosaic_path = args.data / f"mosaic_{rel.num}_z{args.zoom}.png"
    mosaic.save(mosaic_path, release=rel.num, release_date=rel.date, capture_date=cap.date)

    # 3. Database tiles: a grid of centres, each a north-up tile_m square.
    gx = np.arange(centres[0], centres[2] + 1e-6, args.stride_m)
    gy = np.arange(centres[3], centres[1] - 1e-6, -args.stride_m)  # north to south
    track = np.stack([x[::15], y[::15]], axis=1)
    tiles = []
    for yy in gy:
        for xx in gx:
            la, lo = frame.to_latlon(xx, yy)
            d = float(np.min(np.hypot(track[:, 0] - xx, track[:, 1] - yy)))
            tiles.append({"tile_id": len(tiles), "lat": f"{float(la):.7f}", "lon": f"{float(lo):.7f}",
                          "x_m": f"{xx:.1f}", "y_m": f"{yy:.1f}", "dist_to_track_m": f"{d:.1f}"})
    write_csv(args.out / "db_tiles.csv", tiles)

    # 4. Figures.
    plot_overview(args.out / "overview.png", mosaic, frame, tel, queries, centres, flown)
    plot_alignment(args.out / "alignment_check.png", mosaic, queries, args.tile_m, args.tile_px)

    n_near = sum(float(t["dist_to_track_m"]) <= half_diag for t in tiles)
    meta = {
        "source": satellite.ATTRIBUTION,
        "release": {"num": rel.num, "date": rel.date},
        "capture_at_centre": {"date": cap.date, "days_from_flight": (date.fromisoformat(cap.date) - flight).days,
                              "resolution_m": cap.resolution_m, "accuracy_m": cap.accuracy_m,
                              "sensor": cap.sensor, "provider": cap.provider},
        "flight_date_from_srt": flight.isoformat(),
        "zoom": args.zoom,
        "metres_per_pixel_at_centre": round(satellite.metres_per_pixel(frame.lat0, args.zoom), 4),
        "mosaic": {"path": str(mosaic_path), "size_px": list(mosaic.image.shape[1::-1]),
                   "size_m": [round(mosaic.image.shape[1] * satellite.metres_per_pixel(frame.lat0, args.zoom)),
                              round(mosaic.image.shape[0] * satellite.metres_per_pixel(frame.lat0, args.zoom))]},
        "flown_area_m": [round(v, 1) for v in flown],
        "tile_centre_area_m": [round(v, 1) for v in centres],
        "tile_m": args.tile_m, "tile_px": args.tile_px, "tile_metres_per_pixel": round(args.tile_m / args.tile_px, 4),
        "stride_m": args.stride_m,
        "n_tiles": len(tiles), "grid": [len(gx), len(gy)],
        "n_tiles_within_half_footprint_of_track": n_near,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
