"""Step 1: sample query frames from the flight video and attach per-frame telemetry.

Writes sampled frames to --frames-dir (git-ignored, ~210 MB at 1 fps):
  q####_f#####.jpg          sampled frames, full resolution
and small, versioned outputs to --out:
  queries.csv               one row per sampled frame (the query set)
  telemetry.csv             one row per video frame (for time-sync analysis later)
  meta.json                 local-frame origin, rates, camera assumptions, counts
  track.png                 track map with legs and frame footprints (sanity check)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from vpr import geo, telemetry

DATA = Path("data")
DEFAULT_VIDEO = DATA / "dji_20241003234052_0001_s.mp4"
DEFAULT_SRT = DATA / "dji_20241003234052_0001_s.srt"

COLUMNS = ["frame_idx", "t_video", "srt_clock", "lat", "lon", "x_m", "y_m", "rel_alt", "abs_alt",
           "yaw", "pitch", "roll", "speed_mps", "yaw_rate_dps", "phase", "leg"]


def build_telemetry(srt: Path) -> tuple[dict[str, np.ndarray], geo.LocalFrame]:
    tel = telemetry.parse_srt(srt)
    origin = geo.LocalFrame(
        lat0=float((tel["lat"].min() + tel["lat"].max()) / 2),
        lon0=float((tel["lon"].min() + tel["lon"].max()) / 2),
    )
    tel["x_m"], tel["y_m"] = origin.to_xy(tel["lat"], tel["lon"])
    tel["speed_mps"], tel["yaw_rate_dps"] = telemetry.motion(tel["t_video"], tel["x_m"], tel["y_m"], tel["yaw"])
    tel["phase"], tel["leg"] = telemetry.label_phases(tel["t_video"], tel["speed_mps"], tel["yaw_rate_dps"])
    return tel, origin


def sample_indices(n_frames: int, fps: float, rate: float) -> np.ndarray:
    """Frame indices nearest to t = 0, 1/rate, 2/rate, ... seconds."""
    times = np.arange(0.0, n_frames / fps, 1.0 / rate)
    idx = np.unique(np.round(times * fps).astype(int))
    return idx[idx < n_frames]


def frame_paths(frames_dir: Path, idx: np.ndarray) -> dict[int, Path]:
    return {int(i): frames_dir / f"q{q:04d}_f{int(i):05d}.jpg" for q, i in enumerate(idx)}


def extract_frames(video: Path, paths: dict[int, Path], quality: int) -> None:
    """Decode the video once, front to back, and save the wanted frames."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    next(iter(paths.values())).parent.mkdir(parents=True, exist_ok=True)
    for i in range(max(paths) + 1):
        if i not in paths:
            if not cap.grab():
                raise SystemExit(f"video ended early at frame {i}")
            continue
        ok, img = cap.read()
        if not ok:
            raise SystemExit(f"cannot decode frame {i}")
        cv2.imwrite(str(paths[i]), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    cap.release()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def row(tel: dict[str, np.ndarray], i: int) -> dict:
    out = {}
    for c in COLUMNS:
        v = tel[c][i]
        if c in ("lat", "lon"):
            v = f"{v:.7f}"
        elif isinstance(v, (float, np.floating)):
            v = f"{v:.3f}"
        out[c] = v.item() if isinstance(v, np.generic) else v
    return out


def plot_track(path: Path, tel: dict[str, np.ndarray], sampled: np.ndarray, rate: float, every_s: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    leg_color, other_color, footprint_color = "#257de0", "#8c8c8c", "#d4d4d4"
    ink, ink2 = "#191919", "#666666"
    x, y, leg = tel["x_m"], tel["y_m"], tel["leg"]

    fig, ax = plt.subplots(figsize=(8.5, 8.5), dpi=150)
    # Footprints first so the track draws over them; thicker top edge = image "up".
    shown = sampled[:: max(1, int(round(every_s * rate)))]
    for j, i in enumerate(shown):
        w, h = geo.footprint_size_m(tel["rel_alt"][i])
        c = geo.footprint_corners(x[i], y[i], tel["yaw"][i], w, h)
        ring = np.vstack([c, c[:1]])
        ax.plot(ring[:, 0], ring[:, 1], color=footprint_color, lw=0.7,
                label="frame footprint (thick edge = image top)" if j == 0 else None)
        ax.plot(c[:2, 0], c[:2, 1], color=footprint_color, lw=2.4)

    off = np.ma.masked_where(leg > 0, x)
    ax.plot(off, y, color=other_color, lw=2, label="turn / connector")
    for k in range(1, leg.max() + 1):
        sel = np.flatnonzero(leg == k)
        ax.plot(x[sel], y[sel], color=leg_color, lw=2, label="survey leg" if k == 1 else None)
        a, b = sel[int(len(sel) * 0.40)], sel[int(len(sel) * 0.60)]
        ax.annotate("", xy=(x[b], y[b]), xytext=(x[a], y[a]),
                    arrowprops=dict(arrowstyle="-|>", color=leg_color, lw=2, mutation_scale=16))
        m = sel[len(sel) // 2]
        t0, t1 = tel["t_video"][sel[0]], tel["t_video"][sel[-1]]
        ax.annotate(f"leg {k}\n{t0:.0f}-{t1:.0f} s", (x[m], y[m]), xytext=(10, -4),
                    textcoords="offset points", fontsize=8, color=ink,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    ax.plot(x[0], y[0], "o", ms=8, color=ink, mec="white", mew=2)
    ax.annotate("start", (x[0], y[0]), xytext=(8, 6), textcoords="offset points", fontsize=8, color=ink)

    ax.set_aspect("equal")
    ax.set_xlabel("east (m)", color=ink2)
    ax.set_ylabel("north (m)", color=ink2)
    ax.tick_params(colors=ink2, labelsize=8)
    for s in ax.spines.values():
        s.set_color("#d9d9d9")
    ax.grid(color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Flight track: {len(sampled)} frames sampled at {rate:g} fps; footprints every {every_s:.0f} s",
                 color=ink, fontsize=11, loc="left")
    ax.legend(loc="lower left", fontsize=8, frameon=False, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    ap.add_argument("--srt", type=Path, default=DEFAULT_SRT)
    ap.add_argument("--out", type=Path, default=Path("outputs") / "queries")
    ap.add_argument("--frames-dir", type=Path, default=DATA / "frames")
    ap.add_argument("--rate", type=float, default=1.0, help="frames sampled per second of video")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--no-frames", action="store_true", help="skip decoding; write tables and plot only")
    args = ap.parse_args()

    tel, origin = build_telemetry(args.srt)
    n = len(tel["frame_idx"])

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not fps:
        raise SystemExit(f"cannot read frame rate from {args.video}")
    if n_video != n:
        print(f"warning: video reports {n_video} frames but SRT has {n}; using the first {min(n, n_video)}")
        n = min(n, n_video)

    idx = sample_indices(n, fps, args.rate)
    args.out.mkdir(parents=True, exist_ok=True)

    paths = frame_paths(args.frames_dir, idx)
    if not args.no_frames:
        extract_frames(args.video, paths, args.jpeg_quality)
    queries = [{"query_id": q, **row(tel, i), "image": str(paths[int(i)])} for q, i in enumerate(idx)]
    write_csv(args.out / "queries.csv", queries)
    write_csv(args.out / "telemetry.csv", [row(tel, i) for i in range(n)])

    phase = tel["phase"][idx]
    width, height = geo.footprint_size_m(float(np.median(tel["rel_alt"])))
    legs = {int(k): [float(tel["t_video"][tel["leg"] == k][0]), float(tel["t_video"][tel["leg"] == k][-1])]
            for k in range(1, tel["leg"].max() + 1)}
    step = np.hypot(np.diff(tel["x_m"][idx]), np.diff(tel["y_m"][idx]))
    meta = {
        "video": str(args.video), "srt": str(args.srt),
        "video_fps": fps, "n_frames": n, "sample_rate_hz": args.rate, "n_queries": len(idx),
        "origin": {"lat0": origin.lat0, "lon0": origin.lon0},
        "camera_assumption": {"diagonal_fov_deg": geo.DIAGONAL_FOV_DEG,
                              "footprint_m_at_median_alt": [round(width, 1), round(height, 1)]},
        "legs_t_video_s": legs,
        "queries_by_phase": {p: int((phase == p).sum()) for p in ("leg", "connector", "turn")},
        "median_step_between_queries_m": round(float(np.median(step)), 1),
        "track_length_m": round(float(np.hypot(np.diff(tel["x_m"]), np.diff(tel["y_m"])).sum()), 1),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    plot_track(args.out / "track.png", tel, idx, rate=args.rate, every_s=20)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
