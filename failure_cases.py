"""Step 5: pick failure and disagreement cases by fixed rules, and draw each one.

Each rule is applied to the main method (VLAD) results in outputs/results/per_query.csv. A query within
10 s of a case already chosen is skipped, so no two cases show the same stretch of ground. Each case
is one image: the raw frame, the north-up model input, the top-1 tile, and the satellite around the GPS
position, with the frame's measured footprint outlined on both satellite panels and the 330 m tile at
the GPS position dashed.

    python failure_cases.py    # after evaluate.py; writes outputs/results/failure_cases/
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from vpr import geo
from vpr.imaging import query_north_up
from vpr.satellite import Mosaic

INK, INK2, FOOT, GPS = "#191919", "#666666", "#ffffff", "#f2a600"
MIN_GAP_S = 10.0


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def select(rows: list[dict]) -> list[tuple[str, int]]:
    """(rule, query index) pairs, in rule order."""
    f = lambda k: np.array([float(r[k]) for r in rows])
    err, margin, t = f("top1_err_m"), f("margin"), f("t_video")
    phase = np.array([r["phase"] for r in rows])
    tile = np.array([int(r["top1_tile"]) for r in rows])
    rank = np.array([int(r["rank_first_correct_50m"]) for r in rows])
    wrong = err > 50
    picks: list[tuple[str, int]] = []

    def take(rule: str, candidates) -> None:
        for i in candidates:
            if all(abs(t[i] - t[j]) >= MIN_GAP_S for _, j in picks):
                picks.append((rule, int(i)))
                return

    leg = np.flatnonzero(phase == "leg")
    take("largest top-1 error on a survey leg", leg[np.argsort(-err[leg])])
    # Longest run of consecutive survey-leg queries more than 200 m off: its middle query.
    runs, cur = [], []
    for i in range(len(rows)):
        if phase[i] == "leg" and err[i] > 200 and (not cur or i == cur[-1] + 1):
            cur.append(i)
        else:
            if cur:
                runs.append(cur)
            cur = [i] if phase[i] == "leg" and err[i] > 200 else []
    if cur:
        runs.append(cur)
    runs.sort(key=len, reverse=True)
    take("longest run of survey-leg queries more than 200 m off (middle query)", [r[len(r) // 2] for r in runs])
    hubs = collections.Counter(tile[wrong]).most_common(2)
    for n, (hub, count) in enumerate(hubs, 1):
        q = np.flatnonzero((tile == hub) & wrong)
        take(f"tile that is the wrong top-1 for the {'most' if n == 1 else 'second most'} queries "
             f"({count}): its worst query", q[np.argsort(-err[q])])
    far = np.flatnonzero(err > 100)
    take("most confident wrong answer (largest score gap, more than 100 m off)", far[np.argsort(-margin[far])])
    turn = np.flatnonzero(phase == "turn")
    take("largest top-1 error in a turn", turn[np.argsort(-err[turn])])
    near = np.flatnonzero((err > 50) & (err <= 100) & (rank == 2))
    take("typical near miss: 50-100 m off, correct tile ranked 2nd (median error)",
         near[np.argsort(np.abs(err[near] - np.median(err[near])))])
    return picks


def outline_px(cx_m: float, cy_m: float, yaw: float, fw: float, fh: float, size_m: float, px: int) -> np.ndarray:
    """Footprint corners in the pixel coordinates of a north-up crop of size_m centred on (0, 0)."""
    c = geo.footprint_corners(cx_m, cy_m, yaw, fw, fh)
    s = px / size_m
    return np.stack([(c[:, 0] + size_m / 2) * s, (size_m / 2 - c[:, 1]) * s], 1)


GPS_VIEW_M = 420.0  # the GPS panel is wider than a tile so the whole measured footprint is visible


def draw_case(path: Path, n: int, rule: str, row: dict, q: dict, fw: float, mosaic: Mosaic, tiles: list[dict],
              tile_m: float, tile_px: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = cv2.imread(q["image"], cv2.IMREAD_COLOR)
    yaw = float(q["yaw"])
    fh = fw * frame.shape[0] / frame.shape[1]
    north_up, _ = query_north_up(frame, yaw, fw, tile_m, tile_px)  # exactly what the model saw
    t1 = tiles[int(row["top1_tile"])]
    top1 = mosaic.crop(float(t1["lat"]), float(t1["lon"]), tile_m, tile_px)
    gps_px = int(round(tile_px * GPS_VIEW_M / tile_m))
    at_gps = mosaic.crop(float(q["lat"]), float(q["lon"]), GPS_VIEW_M, gps_px)
    # GPS position relative to the top-1 tile centre (metres), to mark it if it falls inside the tile.
    gx, gy = float(q["x_m"]) - float(t1["x_m"]), float(q["y_m"]) - float(t1["y_m"])

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), dpi=100, gridspec_kw={"width_ratios": [16 / 9, 1, 1, 1]})
    panels = [
        (frame, f"frame: {row['phase']}{' ' + row['leg'] if row['phase'] == 'leg' else ''}, "
                f"t = {float(row['t_video']):.0f} s, heading {yaw % 360:.0f}°"),
        (north_up, "north-up model input (330 m)"),
        (top1, f"top-1 tile: {float(row['top1_err_m']):.0f} m from GPS "
               f"(GeM: {float(row['gem_top1_err_m']):.0f} m)"),
        (at_gps, f"satellite at GPS ({GPS_VIEW_M:.0f} m); first correct tile ranked {row['rank_first_correct_50m']}"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img[:, :, ::-1])
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
    # Measured footprint where vision puts the frame (top-1 tile centre) and where GPS puts it.
    axes[2].add_patch(plt.Polygon(outline_px(0, 0, yaw, fw, fh, tile_m, tile_px), fill=False, ec=FOOT, lw=1.4))
    axes[3].add_patch(plt.Polygon(outline_px(0, 0, yaw, fw, fh, GPS_VIEW_M, gps_px), fill=False, ec=FOOT, lw=1.4))
    lo, hi = (GPS_VIEW_M - tile_m) / 2 * gps_px / GPS_VIEW_M, (GPS_VIEW_M + tile_m) / 2 * gps_px / GPS_VIEW_M
    axes[3].plot([lo, hi, hi, lo, lo], [lo, lo, hi, hi, lo], ls="--", color=FOOT, lw=1)  # the tile at GPS
    for ax in axes[2:]:
        ax.set_xlim(0, ax.images[0].get_array().shape[1])
        ax.set_ylim(ax.images[0].get_array().shape[0], 0)
    if abs(gx) < tile_m / 2 and abs(gy) < tile_m / 2:
        s = tile_px / tile_m
        axes[2].plot((gx + tile_m / 2) * s, (tile_m / 2 - gy) * s, "+", color=GPS, ms=14, mew=2.5)
    axes[3].plot(gps_px / 2, gps_px / 2, "+", color=GPS, ms=14, mew=2.5)
    fig.suptitle(f"Case {n} (query {row['query_id']}): {rule}. Score gap {float(row['margin']):.3f}.",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, pil_kwargs={"quality": 88})
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("outputs/results"))
    ap.add_argument("--queries", type=Path, default=Path("outputs/queries"))
    ap.add_argument("--satellite", type=Path, default=Path("outputs/satellite"))
    args = ap.parse_args()
    out = args.results / "failure_cases"
    out.mkdir(parents=True, exist_ok=True)

    rows = read_csv(args.results / "per_query.csv")
    queries = read_csv(args.queries / "queries.csv")
    tiles = read_csv(args.satellite / "db_tiles.csv")
    widths = [float(r["footprint_w_m"]) for r in read_csv(args.queries / "scale.csv")]
    sat = json.loads((args.satellite / "meta.json").read_text())
    mosaic = Mosaic.load(Path(sat["mosaic"]["path"]))

    table = []
    for n, (rule, i) in enumerate(select(rows), 1):
        r, q = rows[i], queries[i]
        path = out / f"case{n}_q{int(r['query_id']):03d}.jpg"
        draw_case(path, n, rule, r, q, widths[i], mosaic, tiles, float(sat["tile_m"]), int(sat["tile_px"]))
        table.append({"case": n, "query_id": r["query_id"], "t_video": r["t_video"], "phase": r["phase"],
                      "leg": r["leg"], "rule": rule, "top1_err_m": r["top1_err_m"], "gem_top1_err_m": r["gem_top1_err_m"],
                      "rank_first_correct_50m": r["rank_first_correct_50m"], "margin": r["margin"],
                      "top1_tile": r["top1_tile"], "image": str(path)})
        print(f"case {n}: query {r['query_id']} ({r['phase']} {r['leg']}, t={float(r['t_video']):.0f} s), "
              f"{float(r['top1_err_m']):.0f} m, rank {r['rank_first_correct_50m']}: {rule}")
    with open(out / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


if __name__ == "__main__":
    main()
