"""Step 1b: measure each frame's ground footprint from the video itself, instead of assuming it.

Between two consecutive sampled frames (1 s apart) the scene shifts by some number of pixels while
the GPS says the drone moved some number of metres. Their ratio is the ground sampling distance
(metres per pixel). No satellite imagery and no retrieval result is used. GPS enters only as distance
travelled over 1 s, never as an absolute position. In a GPS-denied deployment the flight controller's
velocity estimate would play this role.

Why it matters: the SRT altitude is measured from the takeoff point, not from the ground below, so
the true footprint differs from the one computed from an assumed field of view at 200 m.

    python measure_scale.py    # ~1 min; writes outputs/queries/scale.csv, scale.json, scale.png
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from vpr import geo

MIN_MOVE_M = 5.0      # ignore pairs flown below 5 m/s: the GPS distance is too short to be precise
WINDOW_S = 5.0        # smooth the per-pair estimates over +-5 s
INK, INK2, LEG, OTHER = "#191919", "#666666", "#257de0", "#8c8c8c"


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def centre_shift_px(a: np.ndarray, b: np.ndarray, orb, matcher) -> tuple[float, int]:
    """How far the image centre moves from frame a to frame b (similarity fit, RANSAC)."""
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None:
        return float("nan"), 0
    m = matcher.match(da, db)
    if len(m) < 30:
        return float("nan"), 0
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None or inl.sum() < 30:
        return float("nan"), 0
    c = np.array([a.shape[1] / 2, a.shape[0] / 2, 1.0])
    return float(np.linalg.norm(M @ c - c[:2])), int(inl.sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", type=Path, default=Path("outputs/queries"))
    args = ap.parse_args()
    qs = read_csv(args.queries / "queries.csv")
    width_px = cv2.imread(qs[0]["image"], cv2.IMREAD_GRAYSCALE).shape[1]
    assumed_w, _ = geo.footprint_size_m(float(np.median([float(q["rel_alt"]) for q in qs])))

    orb = cv2.ORB_create(4000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    pairs = []  # (t_mid, gsd, inliers, phase)
    prev = cv2.imread(qs[0]["image"], cv2.IMREAD_GRAYSCALE)
    for i in range(1, len(qs)):
        cur = cv2.imread(qs[i]["image"], cv2.IMREAD_GRAYSCALE)
        a, b = qs[i - 1], qs[i]
        moved = float(np.hypot(float(b["x_m"]) - float(a["x_m"]), float(b["y_m"]) - float(a["y_m"])))
        if moved >= MIN_MOVE_M:
            shift, n = centre_shift_px(prev, cur, orb, matcher)
            if n:
                pairs.append(((float(a["t_video"]) + float(b["t_video"])) / 2, moved / shift, n,
                              "leg" if a["phase"] == b["phase"] == "leg" else "other"))
        prev = cur
    t_pair = np.array([p[0] for p in pairs])
    gsd_pair = np.array([p[1] for p in pairs])
    global_gsd = float(np.median(gsd_pair))

    rows = []
    for q in qs:
        t = float(q["t_video"])
        near = np.abs(t_pair - t) <= WINDOW_S
        if near.sum() < 3:  # takeoff hover or a long slow stretch: widen, then fall back to the median
            near = np.abs(t_pair - t) <= 3 * WINDOW_S
        gsd = float(np.median(gsd_pair[near])) if near.sum() >= 3 else global_gsd
        w = gsd * width_px
        rows.append({"query_id": q["query_id"], "t_video": q["t_video"], "phase": q["phase"], "leg": q["leg"],
                     "pairs_used": int(near.sum()), "gsd_m_per_px": f"{gsd:.5f}",
                     "footprint_w_m": f"{w:.1f}", "footprint_h_m": f"{w * 9 / 16:.1f}",
                     "ratio_to_assumed": f"{w / assumed_w:.3f}"})
    with open(args.queries / "scale.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    legs = sorted({int(q["leg"]) for q in qs} - {0})
    ratio = np.array([float(r["ratio_to_assumed"]) for r in rows])
    leg_of = np.array([int(q["leg"]) for q in qs])
    summary = {
        "method": "pixel shift of the image centre between consecutive 1 fps frames (ORB + RANSAC similarity) "
                  "vs GPS distance over the same 1 s; median over +-5 s",
        "pairs": len(pairs), "assumed_footprint_w_m": round(assumed_w, 1),
        "measured_footprint_w_m_median": round(global_gsd * width_px, 1),
        "ratio_median": round(global_gsd * width_px / assumed_w, 3),
        "per_leg_ratio": {f"leg {k}": round(float(np.median(ratio[leg_of == k])), 3) for k in legs},
        "implied_height_above_ground_m_if_fov_is_right": {
            f"leg {k}": round(float(np.median(ratio[leg_of == k])) * 200.0) for k in legs},
    }
    (args.queries / "scale.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    plot(args.queries / "scale.png", t_pair, gsd_pair * width_px, rows, assumed_w, pairs)


def plot(path: Path, t_pair, w_pair, rows, assumed_w, pairs) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    leg_pair = np.array([p[3] == "leg" for p in pairs])
    fig, ax = plt.subplots(figsize=(11, 3.4), dpi=130)
    ax.scatter(t_pair[leg_pair], w_pair[leg_pair], s=9, color=LEG, linewidths=0, label="one frame pair, survey leg")
    ax.scatter(t_pair[~leg_pair], w_pair[~leg_pair], s=9, color=OTHER, linewidths=0, label="one frame pair, turn / connector")
    ax.plot([float(r["t_video"]) for r in rows], [float(r["footprint_w_m"]) for r in rows], color=INK, lw=1.6,
            label="per query (median over ±5 s)")
    ax.axhline(assumed_w, color=INK2, lw=1, ls="--")
    ax.text(max(t_pair), assumed_w - 4, f"assumed: 84° FOV at 200 m = {assumed_w:.0f} m", color=INK2, fontsize=8,
            va="top", ha="right")
    ax.set_xlabel("video time (s)", color=INK2)
    ax.set_ylabel("footprint width (m)", color=INK2)
    ax.set_ylim(min(250, w_pair.min() - 5), max(400, w_pair.max() + 5))
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Footprint width measured from frame-to-frame motion", color=INK, fontsize=11, loc="left")
    ax.legend(loc="lower right", fontsize=8, frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
