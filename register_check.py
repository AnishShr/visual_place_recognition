"""Step 5b: where the frame can be registered precisely, does vision agree with GPS?

Retrieval only places a frame to within ~50 m, which is too coarse to test GPS, heading or time sync.
Here each north-up frame (at its measured scale) is matched to the satellite around its GPS position,
and a RANSAC similarity (rotation, scale, shift) is fitted to the matches. A fit is accepted only if it
is physically plausible: at least 12 inliers, scale within 0.8-1.25 of the measured footprint, rotation
within 10 degrees. For accepted frames:

- shift    = vision position minus GPS position (metres)
- rotation = heading error of the logged gimbal yaw (degrees)
- scale    = error of the measured footprint

A time offset between video and SRT would make the rotation error grow with the yaw rate in turns,
and the shift grow with speed along the track. Both are fitted. This is a diagnostic, not part of the
retrieval pipeline, and nothing is tuned on it.

Matches come from two detectors, SIFT and ORB, which fire on different structures. Three fits are made
per frame from the same matches: SIFT only, ORB only, and both pooled into one fit (a match found by
both detectors at the same place is counted once). The pooled fit is the main result; the other two are
reported for comparison. (The first version used SIFT only; ORB and pooling were added later, with the
acceptance rule unchanged.)

    python register_check.py                   # ~2 min on 8 CPU cores -> outputs/results/registration.{csv,json}
    python register_check.py --detector sift   # make SIFT only the main result instead
"""
from __future__ import annotations

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from vpr.imaging import query_north_up
from vpr.satellite import Mosaic

MPP = 0.4            # work near the imagery's native resolution (zoom 18: 0.40 m/px)
CANVAS_M = 420.0     # query canvas: holds the largest measured footprint rotated
WINDOW_M = 700.0     # satellite search window around the GPS position
MIN_INLIERS, SCALE_OK, ROT_OK = 12, (0.8, 1.25), 10.0
RATIO = 0.85         # Lowe's ratio test
DEDUP_PX = 3.0       # pooled fit: matches within this many pixels on both sides count once
FITS = ("both", "sift", "orb")
FIELDS = ("accepted", "inliers", "scale", "rotation_deg", "east_m", "north_m")

_mosaic: Mosaic | None = None


def _init(mosaic_path: str) -> None:
    global _mosaic
    _mosaic = Mosaic.load(Path(mosaic_path))
    cv2.setNumThreads(1)


def _matches(det, norm: int, gq: np.ndarray, mq: np.ndarray, gs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ratio-test matches from frame to satellite: (frame points, satellite points), pixels."""
    kq, dq = det.detectAndCompute(gq, mq)
    ks, ds = det.detectAndCompute(gs, None)
    if dq is None or ds is None or len(kq) < 2 or len(ks) < 2:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    pairs = cv2.BFMatcher(norm).knnMatch(dq, ds, k=2)
    good = [a for a, b in (p for p in pairs if len(p) == 2) if a.distance < RATIO * b.distance]
    return (np.float32([kq[g.queryIdx].pt for g in good]).reshape(-1, 2),
            np.float32([ks[g.trainIdx].pt for g in good]).reshape(-1, 2))


def _fit(src: np.ndarray, dst: np.ndarray, canvas_hw: tuple[int, int], sat_hw: tuple[int, int]) -> dict:
    out = {"accepted": 0, "inliers": 0}
    if len(src) < MIN_INLIERS:
        return out
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=6.0,
                                         maxIters=20000, confidence=0.999)
    if M is None:
        return out
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))  # image axes, y down: positive = clockwise
    centre = M @ np.array([canvas_hw[1] / 2, canvas_hw[0] / 2, 1.0])
    out.update(inliers=int(inl.sum()), scale=round(scale, 3), rotation_deg=round(rot, 2),
               east_m=round(float(centre[0] - sat_hw[1] / 2) * MPP, 1),
               north_m=round(-float(centre[1] - sat_hw[0] / 2) * MPP, 1))
    out["accepted"] = int(out["inliers"] >= MIN_INLIERS and SCALE_OK[0] <= scale <= SCALE_OK[1] and abs(rot) <= ROT_OK)
    return out


def register(job: tuple[dict, float]) -> dict:
    q, fw = job
    clahe = cv2.createCLAHE(2.0, (8, 8))
    gray = lambda im: clahe.apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    frame = cv2.imread(q["image"], cv2.IMREAD_COLOR)
    canvas, mask = query_north_up(frame, float(q["yaw"]), fw, CANVAS_M, int(CANVAS_M / MPP))
    sat = _mosaic.crop(float(q["lat"]), float(q["lon"]), WINDOW_M, int(WINDOW_M / MPP))
    gq, gs, mq = gray(canvas), gray(sat), mask.astype(np.uint8) * 255
    m = {"sift": _matches(cv2.SIFT_create(nfeatures=8000), cv2.NORM_L2, gq, mq, gs),
         "orb": _matches(cv2.ORB_create(nfeatures=8000), cv2.NORM_HAMMING, gq, mq, gs)}
    src = np.concatenate([m["sift"][0], m["orb"][0]])
    dst = np.concatenate([m["sift"][1], m["orb"][1]])
    if len(src):  # the two detectors often fire on the same corner: count such a match once
        _, keep = np.unique(np.c_[np.round(src / DEDUP_PX), np.round(dst / DEDUP_PX)], axis=0, return_index=True)
        keep = np.sort(keep)
        src, dst = src[keep], dst[keep]
    hw_c, hw_s = canvas.shape[:2], sat.shape[:2]
    return {"both": _fit(src, dst, hw_c, hw_s), "sift": _fit(*m["sift"], hw_c, hw_s), "orb": _fit(*m["orb"], hw_c, hw_s)}


def summarize(rows: list[dict], course: np.ndarray, block: int) -> dict:
    """Acceptance counts, offsets, and the time-offset fits for one set of per-query fits."""
    acc = [r for r in rows if r["accepted"] == 1]
    phase = np.array([r["phase"] for r in rows])
    leg = np.array([r["leg"] for r in rows])
    ok = np.array([r["accepted"] == 1 for r in rows])
    summary = {"accepted": int(ok.sum()), "of": len(rows),
               "accepted_by_phase": {p: f"{int(ok[phase == p].sum())}/{int((phase == p).sum())}"
                                     for p in ("leg", "connector", "turn")},
               "accepted_by_leg": {f"leg {k}": f"{int(ok[leg == k].sum())}/{int((leg == k).sum())}"
                                   for k in sorted(set(leg) - {"0"})}}
    if len(acc) < 10:
        return summary
    f = lambda k: np.array([float(r[k]) for r in acc])
    e, n, rot, rate, sc = f("east_m"), f("north_m"), f("rotation_deg"), f("yaw_rate_dps"), f("scale")
    d = np.hypot(e, n)
    # Time offset from heading: rotation error = dt * yaw rate (least squares through zero).
    dt_yaw = float(np.sum(rot * rate) / np.sum(rate ** 2))
    # Time offset from position: shift = fixed map offset + dt * velocity (legs alternate direction).
    idx = np.flatnonzero(ok)
    vel = course[idx] * np.array([float(rows[i]["speed_mps"]) for i in idx])[:, None]
    a = np.zeros((2 * len(idx), 3))
    a[0::2, 0], a[1::2, 1], a[0::2, 2], a[1::2, 2] = 1, 1, vel[:, 0], vel[:, 1]
    y = np.stack([e, n], 1)

    def fit(sel: np.ndarray) -> np.ndarray:
        return np.linalg.lstsq(a.reshape(-1, 2, 3)[sel].reshape(-1, 3), y[sel].reshape(-1), rcond=None)[0]

    b_e, b_n, dt_pos = fit(np.arange(len(idx)))
    # 95% interval: resample blocks of about one frame length of consecutive queries (as in evaluate.py).
    blocks = [np.flatnonzero((idx >= s0) & (idx < s0 + block)) for s0 in range(0, len(rows), block)]
    blocks = [bl for bl in blocks if len(bl)]
    rng = np.random.default_rng(0)
    boot = np.array([fit(np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]))
                     for _ in range(2000)])
    lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
    summary.update({
        "offset_m": {"median": round(float(np.median(d)), 1), "p90": round(float(np.percentile(d, 90)), 1),
                     "max": round(float(d.max()), 1)},
        "mean_offset_east_north_m": [round(float(e.mean()), 1), round(float(n.mean()), 1)],
        "rotation_deg": {"median_abs": round(float(np.median(np.abs(rot))), 2),
                         "p90_abs": round(float(np.percentile(np.abs(rot), 90)), 2)},
        "scale": {"median": round(float(np.median(sc)), 3), "p10": round(float(np.percentile(sc, 10)), 3),
                  "p90": round(float(np.percentile(sc, 90)), 3)},
        "heading_time_offset_s": round(dt_yaw, 3),
        "position_fit": {"map_offset_east_m": [round(float(b_e), 1), round(float(lo[0]), 1), round(float(hi[0]), 1)],
                         "map_offset_north_m": [round(float(b_n), 1), round(float(lo[1]), 1), round(float(hi[1]), 1)],
                         "time_offset_s": [round(float(dt_pos), 3), round(float(lo[2]), 3), round(float(hi[2]), 3)],
                         "note": "value, 95% block-bootstrap interval; vision - GPS = map offset + dt * velocity"},
        "max_abs_yaw_rate_in_accepted_dps": round(float(np.abs(rate).max()), 1),
    })
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", choices=FITS, default="both",
                    help="which fit is the main result: both = SIFT and ORB matches pooled (default)")
    ap.add_argument("--queries", type=Path, default=Path("outputs/queries"))
    ap.add_argument("--satellite", type=Path, default=Path("outputs/satellite"))
    ap.add_argument("--out", type=Path, default=Path("outputs/results"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    with open(args.queries / "queries.csv", newline="") as f:
        qs = list(csv.DictReader(f))
    with open(args.queries / "scale.csv", newline="") as f:
        widths = [float(r["footprint_w_m"]) for r in csv.DictReader(f)]
    sat = json.loads((args.satellite / "meta.json").read_text())
    with Pool(args.workers, initializer=_init, initargs=(sat["mosaic"]["path"],)) as pool:
        res = pool.map(register, list(zip(qs, widths)), chunksize=4)

    def rows_for(name: str) -> list[dict]:
        return [{"query_id": q["query_id"], "t_video": q["t_video"], "phase": q["phase"], "leg": q["leg"],
                 "yaw": q["yaw"], "yaw_rate_dps": q["yaw_rate_dps"], "speed_mps": q["speed_mps"],
                 **{k: r[name].get(k, "") for k in FIELDS}} for q, r in zip(qs, res)]

    rows = rows_for(args.detector)
    for row, r in zip(rows, res):
        row.update({f"accepted_{name}": r[name]["accepted"] for name in FITS})
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "registration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Course over ground at each query, from the full telemetry (as in evaluate.py).
    with open(args.queries / "telemetry.csv", newline="") as f:
        tel = list(csv.DictReader(f))
    txy = np.array([[float(t["x_m"]), float(t["y_m"])] for t in tel])
    fi = np.array([int(q["frame_idx"]) for q in qs])
    course = txy[np.clip(fi + 15, 0, len(tel) - 1)] - txy[np.clip(fi - 15, 0, len(tel) - 1)]
    course /= np.maximum(np.linalg.norm(course, axis=1, keepdims=True), 1e-9)
    # Bootstrap block: about one frame length of consecutive queries (as in evaluate.py).
    meta_q = json.loads((args.queries / "meta.json").read_text())
    fh = json.loads((args.queries / "scale.json").read_text())["measured_footprint_w_m_median"] * 9 / 16
    block = max(1, int(round(fh / meta_q["median_step_between_queries_m"])))

    summary = {"detector": args.detector, **summarize(rows, course, block),
               "by_detector": {name: summarize(rows_for(name), course, block) for name in FITS}}
    (args.out / "registration.json").write_text(json.dumps(summary, indent=2))
    print(f"main result: {args.detector}" + (" (SIFT and ORB matches pooled)" if args.detector == "both" else ""))
    for name in FITS:
        s = summary["by_detector"][name]
        line = f"  {name:4s}: {s['accepted']}/{s['of']} frames registered"
        if "offset_m" in s:
            pf = s["position_fit"]
            line += (f"; vision - GPS median {s['offset_m']['median']} m (p90 {s['offset_m']['p90']} m);"
                     f" time offset {pf['time_offset_s'][0]} s [{pf['time_offset_s'][1]}, {pf['time_offset_s'][2]}]")
        print(line)


if __name__ == "__main__":
    main()
