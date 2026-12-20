"""Watch the flight: the drone video next to a satellite map with the GPS track and the VPR estimate.

Opens a window that plays the video. Left: the footage with the current VPR result, and below it each
query's top-1 error over time with a cursor. Right: the satellite map with the GPS track (white), the
camera's measured footprint, and each query's top-1 tile centre (blue within 50 m of GPS, amber further
off); the line from the GPS position to the current VPR estimate is the disagreement. Below the map:
the current query as the model saw it (north-up), its top-1 tile, and the satellite at its GPS
position, all 330 m wide.

VPR runs on one frame per second (the queries), so the estimate updates once per second and is held in
between. The VPR results are read from the earlier steps' outputs, not recomputed.

Keys: space pause/resume, left/right (or a/d) 5 s back/forward, + and - speed, 1-7 jump to a failure
case, q or Esc quit.

    python visualize.py                       # play in a window, real time
    python visualize.py --start 80 --speed 2  # start at 80 s, twice as fast
    python visualize.py --save data/replay/flight.mp4 --speed 2    # write a video file instead
    python visualize.py --save preview.gif --speed 12 --scale 0.375  # looping GIF for a README
    python visualize.py --still 84            # one frame as JPEG -> outputs/results/visualization_still.jpg
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vpr import geo
from vpr.imaging import query_north_up
from vpr.satellite import Mosaic

W, H = 1920, 1080
VID = (0, 0, 1152, 648)  # x, y, w, h on the canvas
CHART = (0, 648, 1152, 432)
MAP = (1152, 0, 768, 768)
THUMBS = (1152, 768, 768, 312)
THUMB_PX = 232
HEADLINE_M = 50.0
MAP_MARGIN_M = 120.0

# Dark theme. The series colours are the dark-mode steps of the blue/amber used in the other figures
# (checked with the dataviz palette validator: CVD delta E 28, contrast >= 3:1 on the surface).
SURFACE, INK, INK2, GRID = "#191919", "#ececec", "#a0a0a0", "#3a3a3a"
OK_C, BAD_C, GPS_C, TRACK_C = "#338ced", "#d28e05", "#f4f4f4", "#c8c8c8"
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
SH = 4  # sub-pixel bits for OpenCV drawing


def bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def fx(p) -> np.ndarray:
    """Float pixel coordinates -> OpenCV fixed point."""
    return np.round(np.asarray(p, dtype=np.float64) * (1 << SH)).astype(np.int32)


def dot(img, p, r, fill, ring=None, ring_w=2.0) -> None:
    c = tuple(int(v) for v in fx(p))
    if ring is not None:
        cv2.circle(img, c, int(round((r + ring_w) * (1 << SH))), bgr(ring), -1, cv2.LINE_AA, SH)
    cv2.circle(img, c, int(round(r * (1 << SH))), bgr(fill), -1, cv2.LINE_AA, SH)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def pil_draw(img: np.ndarray, fn) -> np.ndarray:
    """Run fn(ImageDraw) on a BGR array and return the result."""
    im = Image.fromarray(np.ascontiguousarray(img[:, :, ::-1]))
    fn(ImageDraw.Draw(im))
    return np.asarray(im)[:, :, ::-1].copy()


def rgba_patch(size: tuple[int, int], fn) -> tuple[np.ndarray, np.ndarray]:
    """Draw on a transparent patch; return (BGR, alpha in [0, 1])."""
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    fn(ImageDraw.Draw(im))
    a = np.asarray(im)
    return a[:, :, 2::-1].astype(np.float32), a[:, :, 3:4].astype(np.float32) / 255


def blend(dst: np.ndarray, x: int, y: int, patch: tuple[np.ndarray, np.ndarray]) -> None:
    rgb, a = patch
    h, w = a.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    sl = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    region = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = (region * (1 - a[sl]) + rgb[sl] * a[sl]).astype(np.uint8)


def shade(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, keep: float = 0.3) -> None:
    """Darken a box towards the surface colour (a translucent panel behind text)."""
    s = np.array(bgr(SURFACE), np.float32)
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1].astype(np.float32) * keep + s * (1 - keep)).astype(np.uint8)


class MapView:
    """A north-up satellite crop in local metres, and the metres -> pixel transform."""

    def __init__(self, mosaic: Mosaic, frame: geo.LocalFrame, cx: float, cy: float, side_m: float, px: int):
        lat, lon = frame.to_latlon(cx, cy)
        img = mosaic.crop(float(lat), float(lon), side_m, px)
        self.bg = (img.astype(np.float32) * 0.72).astype(np.uint8)  # darker, so the overlays stand out
        self.cx, self.cy, self.side, self.s = cx, cy, side_m, px / side_m

    def px(self, x, y) -> np.ndarray:
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        return np.stack([(x - self.cx + self.side / 2) * self.s, (self.side / 2 - (y - self.cy)) * self.s], -1)


class Dashboard:
    def __init__(self, args):
        qdir, sdir, rdir = args.queries, args.satellite, args.results
        meta_q = json.loads((qdir / "meta.json").read_text())
        self.fps, self.video = meta_q["video_fps"], meta_q["video"]
        frame = geo.LocalFrame(**meta_q["origin"])

        tel = read_csv(qdir / "telemetry.csv")
        self.tx = np.array([float(r["x_m"]) for r in tel])
        self.ty = np.array([float(r["y_m"]) for r in tel])
        self.tyaw = np.array([float(r["yaw"]) for r in tel])
        self.n_frames = len(tel)

        self.q = read_csv(qdir / "queries.csv")
        self.r = read_csv(rdir / "per_query.csv")
        assert [a["query_id"] for a in self.q] == [b["query_id"] for b in self.r], "queries and results differ"
        g = lambda rows, k: np.array([float(x[k]) for x in rows])
        self.qframe = np.array([int(x["frame_idx"]) for x in self.q])
        self.qt, self.qx, self.qy = g(self.r, "t_video"), g(self.r, "x_m"), g(self.r, "y_m")
        self.px1, self.py1, self.err = g(self.r, "top1_x_m"), g(self.r, "top1_y_m"), g(self.r, "top1_err_m")
        self.ok = self.err <= HEADLINE_M
        self.widths = g(read_csv(qdir / "scale.csv"), "footprint_w_m")
        self.tiles = read_csv(sdir / "db_tiles.csv")
        sat = json.loads((sdir / "meta.json").read_text())
        self.tile_m = float(sat["tile_m"])
        self.mosaic = Mosaic.load(Path(sat["mosaic"]["path"]))
        cases_csv = rdir / "failure_cases" / "cases.csv"
        self.cases = {int(c["query_id"]): int(c["case"]) for c in read_csv(cases_csv)} if cases_csv.exists() else {}
        self.case_frame = {self.cases[int(q["query_id"])]: int(self.qframe[i])
                           for i, q in enumerate(self.q) if int(q["query_id"]) in self.cases}
        self.legs = {int(k): v for k, v in meta_q["legs_t_video_s"].items()}
        phase = [r["phase"] for r in tel]
        self.turns = self._spans([p == "turn" for p in phase])
        self.headline = f"R@1 = {self.ok.mean():.2f} at {HEADLINE_M:.0f} m over {len(self.q)} queries"

        # Map window: the whole track and every top-1 estimate, plus a margin; square.
        xs, ys = np.r_[self.tx, self.px1], np.r_[self.ty, self.py1]
        side = max(np.ptp(xs), np.ptp(ys)) + 2 * MAP_MARGIN_M
        self.map = MapView(self.mosaic, frame, (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, side, MAP[2])
        self.trail_px = self.map.px(self.tx, self.ty)
        self.map_base = self._map_base()
        self.chart_full, self.chart_dim, self.chart_xy, self.chart_rows = self._chart()
        self.static = self._static_canvas()
        self._qcache: dict[int, tuple] = {}
        self._hudcache: dict[str, tuple] = {}

    # --- static layers -------------------------------------------------------------------------

    def _spans(self, flags: list[bool]) -> list[tuple[float, float]]:
        spans, start = [], None
        for i, f in enumerate(flags + [False]):
            if f and start is None:
                start = i
            elif not f and start is not None:
                spans.append((start / self.fps, i / self.fps))
                start = None
        return spans

    def _map_base(self) -> np.ndarray:
        mv, img = self.map, self.map.bg.copy()
        faint = img.copy()
        cv2.polylines(faint, [fx(self.trail_px[::3])], False, bgr(GPS_C), 2, cv2.LINE_AA, SH)
        img = cv2.addWeighted(faint, 0.3, img, 0.7, 0)  # the whole planned track, faint
        # Legend.
        shade(img, 10, 10, 330, 138)
        rows = [("GPS track and position", "line"), ("Camera footprint (measured)", "box"),
                ("VPR top-1: within 50 m of GPS", "ok"), ("VPR top-1: more than 50 m off", "bad")]
        for i, (_, kind) in enumerate(rows):
            y = 52 + i * 22
            if kind == "line":
                cv2.line(img, (22, y), (46, y), bgr(GPS_C), 2, cv2.LINE_AA)
            elif kind == "box":
                cv2.rectangle(img, (25, y - 6), (43, y + 6), bgr(GPS_C), 1, cv2.LINE_AA)
            else:
                dot(img, (34, y), 5, OK_C if kind == "ok" else BAD_C, ring=SURFACE, ring_w=1.5)
        # Scale bar (500 m) and north arrow.
        bar = 500 * mv.s
        x0, y0 = 22, MAP[3] - 30
        cv2.line(img, (x0, y0), (int(x0 + bar), y0), bgr(GPS_C), 2, cv2.LINE_AA)
        for xx in (x0, int(x0 + bar)):
            cv2.line(img, (xx, y0 - 5), (xx, y0 + 5), bgr(GPS_C), 2, cv2.LINE_AA)
        nx = 306  # north arrow, inside the legend box (the track never passes there)
        cv2.arrowedLine(img, (nx, 66), (nx, 26), bgr(GPS_C), 2, cv2.LINE_AA, tipLength=0.3)

        def text(d: ImageDraw.ImageDraw):
            d.text((20, 18), "Satellite map", font=font(15, True), fill=INK)
            for i, (label, _) in enumerate(rows):
                d.text((56, 52 + i * 22), label, font=font(13), fill=INK, anchor="lm")
            d.text((x0 + bar / 2, y0 - 10), "500 m", font=font(13), fill=INK, anchor="ms", stroke_width=2,
                   stroke_fill=SURFACE)
            d.text((nx, 72), "N", font=font(14, True), fill=INK, anchor="mt")
            d.text((MAP[2] - 10, MAP[3] - 10), "Imagery: Esri Wayback, Maxar WorldView-3, 16 Aug 2024",
                   font=font(11), fill=INK2, anchor="rd", stroke_width=2, stroke_fill=SURFACE)
        return pil_draw(img, text)

    def _chart(self):
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        w, h = CHART[2], CHART[3]
        t_end = self.n_frames / self.fps
        out = []
        for alpha in (1.0, 0.22):
            fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=SURFACE)
            ax = fig.add_axes((0.075, 0.15, 0.905, 0.62), facecolor=SURFACE)
            for a, b in self.turns:
                ax.axvspan(a, b, color="#ffffff", alpha=0.06, lw=0)
            ax.axhline(HEADLINE_M, color=INK2, lw=1, ls=(0, (4, 3)))
            ax.text(t_end - 1, HEADLINE_M * 1.12, "50 m", color=INK2, fontsize=9, ha="right", va="bottom")
            e = np.maximum(self.err, 3)
            ax.scatter(self.qt[self.ok], e[self.ok], s=16, color=OK_C, lw=0, alpha=alpha)
            ax.scatter(self.qt[~self.ok], e[~self.ok], s=16, color=BAD_C, lw=0, alpha=alpha)
            for i, q in enumerate(self.q):
                if int(q["query_id"]) in self.cases:
                    ax.annotate(f"case {self.cases[int(q['query_id'])]}", (self.qt[i], e[i]), xytext=(0, 7),
                                textcoords="offset points", ha="center", va="bottom", color=INK2, fontsize=8)
            ax.set_yscale("log")
            ax.set_ylim(3, 3000)
            ax.set_xlim(0, t_end)
            ax.set_yticks([10, 50, 100, 500, 1000], ["10 m", "50 m", "100 m", "500 m", "1 km"])
            ax.minorticks_off()
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.tick_params(colors=INK2, labelsize=9, length=0)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            ax.set_xlabel("video time (s)", color=INK2, fontsize=9)
            for leg, (a, b) in self.legs.items():
                ax.text((a + b) / 2, 1.02, f"leg {leg}", transform=ax.get_xaxis_transform(), ha="center",
                        va="bottom", color=INK2, fontsize=9)
            fig.text(0.075, 0.93, "VPR top-1 tile: distance from GPS", color=INK, fontsize=13, weight="bold",
                     va="center")
            fig.text(0.075, 0.865, f"one dot per query (1 per second), log scale, shaded = turns.  {self.headline}",
                     color=INK2, fontsize=10, va="center")
            handles = [Line2D([], [], marker="o", ls="", color=OK_C, ms=6, label="within 50 m of GPS"),
                       Line2D([], [], marker="o", ls="", color=BAD_C, ms=6, label="more than 50 m off")]
            fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.97), ncol=2, frameon=False,
                       labelcolor=INK2, fontsize=10, handletextpad=0.3, columnspacing=1.2)
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())[:, :, 2::-1].copy()
            if not out:
                d = ax.transData.transform(np.c_[self.qt, e])
                xy = np.c_[d[:, 0], h - d[:, 1]]
                bb = ax.get_window_extent()
                rows = (int(h - bb.y1), int(h - bb.y0))
                x_of_t = lambda t, a0=ax.transData.transform((0, 10))[0], a1=ax.transData.transform((t_end, 10))[0]: \
                    a0 + (a1 - a0) * t / t_end
            out.append(img)
            plt.close(fig)
        return out[0], out[1], (xy, x_of_t), rows

    def _static_canvas(self) -> np.ndarray:
        c = np.zeros((H, W, 3), np.uint8)
        c[:] = bgr(SURFACE)
        return c

    # --- per-query layers ----------------------------------------------------------------------

    def _query_layers(self, i: int):
        if i in self._qcache:
            return self._qcache[i]
        self._qcache.clear()
        mv = self.map
        # Map up to this query: GPS trail to the query frame, the recent VPR track, every VPR estimate so far.
        m = self.map_base.copy()
        f = self.qframe[i]
        cv2.polylines(m, [fx(self.trail_px[: f + 1 : 3])], False, bgr(GPS_C), 2, cv2.LINE_AA, SH)
        v = mv.px(self.px1[: i + 1], self.py1[: i + 1])
        lo = max(0, i - 10)
        if i > lo:
            cv2.polylines(m, [fx(v[lo:])], False, bgr(TRACK_C), 1, cv2.LINE_AA, SH)
        for j in range(i):
            dot(m, v[j], 3.5, OK_C if self.ok[j] else BAD_C, ring=SURFACE, ring_w=1.2)

        # Thumbnails: the model input, the top-1 tile, the satellite at GPS (330 m each, north up).
        q, r = self.q[i], self.r[i]
        img = cv2.imread(q["image"], cv2.IMREAD_COLOR)
        north_up, _ = query_north_up(img, float(q["yaw"]), self.widths[i], self.tile_m, THUMB_PX)
        t1 = self.tiles[int(r["top1_tile"])]
        top1 = self.mosaic.crop(float(t1["lat"]), float(t1["lon"]), self.tile_m, THUMB_PX)
        at_gps = self.mosaic.crop(float(q["lat"]), float(q["lon"]), self.tile_m, THUMB_PX)
        col = OK_C if self.ok[i] else BAD_C
        panel = np.zeros((THUMBS[3], THUMBS[2], 3), np.uint8)
        panel[:] = bgr(SURFACE)
        gap = (THUMBS[2] - 3 * THUMB_PX) // 4
        xs = [gap + k * (THUMB_PX + gap) for k in range(3)]
        y0 = 34
        for x, im in zip(xs, (north_up, top1, at_gps)):
            panel[y0 : y0 + THUMB_PX, x : x + THUMB_PX] = im
        cv2.rectangle(panel, (xs[1] - 3, y0 - 3), (xs[1] + THUMB_PX + 2, y0 + THUMB_PX + 2), bgr(col), 3)
        err = self.err[i]
        labels = ["Drone frame (model input)", f"VPR top-1 tile: {err:,.0f} m off", "Satellite at GPS"]

        def text(d: ImageDraw.ImageDraw):
            for x, s in zip(xs, labels):
                d.text((x + THUMB_PX / 2, 18), s, font=font(14, True), fill=INK, anchor="mm")
            d.text((THUMBS[2] / 2, y0 + THUMB_PX + 22), "each 330 m square, north up, at the scale the model sees",
                   font=font(12), fill=INK2, anchor="mm")
        panel = pil_draw(panel, text)

        # Status box over the video.
        phase = r["phase"]
        where = f"survey leg {r['leg']}" if phase == "leg" else phase
        case = self.cases.get(int(r["query_id"]))
        rank = int(r["rank_first_correct_50m"])
        lines = [
            (f"t = {self.qt[i]:.0f} s   |   {where}"
             + (f"   |   failure case {case}" if case else ""), font(15), INK2),
            (f"VPR top-1 tile: {err:,.0f} m from GPS" + ("  (correct)" if self.ok[i] else ""), font(20, True), INK),
            (f"query {int(r['query_id'])}   |   first correct tile ranked {rank}   |   score gap {float(r['margin']):.3f}",
             font(15), INK2),
        ]

        def status(d: ImageDraw.ImageDraw):
            d.rounded_rectangle((0, 0, 700, 104), radius=8, fill=(25, 25, 25, 205))
            d.ellipse((16, 44, 32, 60), fill=col)
            d.text((16, 22), lines[0][0], font=lines[0][1], fill=lines[0][2], anchor="lm")
            d.text((42, 52), lines[1][0], font=lines[1][1], fill=lines[1][2], anchor="lm")
            d.text((16, 82), lines[2][0], font=lines[2][1], fill=lines[2][2], anchor="lm")
        box = rgba_patch((701, 105), status)

        f15, s = font(15, True), f"{err:,.0f} m"

        def dist_label(d: ImageDraw.ImageDraw):
            d.text((4, 4), s, font=f15, fill=INK, stroke_width=3, stroke_fill=SURFACE)
        label = rgba_patch((int(f15.getlength(s)) + 10, 28), dist_label)
        self._qcache[i] = (m, panel, box, label, v[i])
        return self._qcache[i]

    # --- one output frame ----------------------------------------------------------------------

    def _hud(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        if text not in self._hudcache:
            f13 = font(13)
            w = int(f13.getlength(text)) + 24

            def draw(d: ImageDraw.ImageDraw):
                d.rounded_rectangle((0, 0, w - 1, 27), radius=6, fill=(25, 25, 25, 205))
                d.text((12, 14), text, font=f13, fill=INK2, anchor="lm")
            self._hudcache[text] = rgba_patch((w, 28), draw)
        return self._hudcache[text]

    def render(self, f: int, video_img: np.ndarray, hud: str | None = None) -> np.ndarray:
        i = max(0, int(np.searchsorted(self.qframe, f, side="right")) - 1)
        m, panel, box, label, vpr = self._query_layers(i)
        canvas = self.static.copy()

        # Video, status box, and the playback line (speed, keys) at the bottom.
        x, y, w, h = VID
        canvas[y : y + h, x : x + w] = cv2.resize(video_img, (w, h), interpolation=cv2.INTER_AREA)
        blend(canvas, x + 16, y + 16, box)
        if hud:
            blend(canvas, x + 16, y + h - 16 - 28, self._hud(hud))

        # Map: trail since the query, footprint, GPS position, current VPR estimate and the disagreement.
        mp = m.copy()
        qf = self.qframe[i]
        if f > qf:
            cv2.polylines(mp, [fx(self.trail_px[qf : f + 1])], False, bgr(GPS_C), 2, cv2.LINE_AA, SH)
        fw = float(np.interp(f / self.fps, self.qt, self.widths))
        corners = geo.footprint_corners(self.tx[f], self.ty[f], self.tyaw[f], fw, fw * 9 / 16)
        cv2.polylines(mp, [fx(self.map.px(corners[:, 0], corners[:, 1]))], True, bgr(GPS_C), 2, cv2.LINE_AA, SH)
        col = OK_C if self.ok[i] else BAD_C
        gq = self.map.px(self.qx[i], self.qy[i])
        cv2.line(mp, tuple(int(a) for a in fx(gq)), tuple(int(a) for a in fx(vpr)), bgr(col), 2, cv2.LINE_AA, SH)
        dot(mp, self.trail_px[f], 5, GPS_C, ring=SURFACE, ring_w=2)
        dot(mp, vpr, 7, col, ring=GPS_C, ring_w=2)
        lw = label[1].shape[1]  # keep the label inside the map: right/above the marker unless there is no room
        lx = int(vpr[0]) + 12 if vpr[0] + 12 + lw <= MAP[2] else int(vpr[0]) - 12 - lw
        ly = int(vpr[1]) - 34 if vpr[1] >= 34 else int(vpr[1]) + 10
        blend(mp, lx, ly, label)
        x, y, w, h = MAP
        canvas[y : y + h, x : x + w] = mp

        # Chart: the past at full strength, the future dimmed, a cursor and the current query ringed.
        ch = self.chart_dim.copy()
        xy, x_of_t = self.chart_xy
        xc = int(round(x_of_t(f / self.fps)))
        ch[:, : xc + 1] = self.chart_full[:, : xc + 1]
        r0, r1 = self.chart_rows
        cv2.line(ch, (xc, r0), (xc, r1), bgr(INK), 1, cv2.LINE_AA)
        cv2.circle(ch, tuple(int(a) for a in fx(xy[i])), int(7 * (1 << SH)), bgr(INK), 2, cv2.LINE_AA, SH)
        x, y, w, h = CHART
        canvas[y : y + h, x : x + w] = ch

        x, y, w, h = THUMBS
        canvas[y : y + h, x : x + w] = panel
        return canvas


KEYS_BACK = {65361, 2424832, 63234, ord("a")}  # left arrow on Linux / Windows / macOS, or a
KEYS_FWD = {65363, 2555904, 63235, ord("d")}
SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
CONTROLS = "space pause   |   \u2190 \u2192 5 s   |   + \u2212 speed   |   1\u20137 failure case   |   q quit"


def play(db: Dashboard, cap: cv2.VideoCapture, start_f: int, speed: float, window_scale: float) -> None:
    """Play in a window, keeping to the wall clock (frames are skipped if rendering falls behind)."""
    win = "VPR vs GPS"
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    except cv2.error:
        raise SystemExit("This OpenCV build cannot open windows (opencv-python-headless?). Fix:\n"
                         "  pip uninstall -y opencv-python-headless && pip install opencv-python")
    cv2.resizeWindow(win, int(W * window_scale), int(H * window_scale))
    si = min(range(len(SPEEDS)), key=lambda k: abs(SPEEDS[k] - speed))
    last = db.n_frames - 1

    def seek(target: int):
        target = int(np.clip(target, 0, last))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, im = cap.read()
        return target, (im if ok else None)

    f, img = seek(start_f)
    paused, shown = False, None
    clock0, f0 = time.perf_counter(), f
    while True:
        if img is not None and (f, paused, si) != shown:
            hud = ("paused" if paused else f"{SPEEDS[si]:g}x speed") + "      " + CONTROLS
            cv2.imshow(win, db.render(f, img, hud))
            shown = (f, paused, si)
        key = cv2.waitKeyEx(30 if paused else 1)
        if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        target = None
        if key == ord(" "):
            paused = not paused
            if not paused and f >= last:  # resume at the end: start over
                target = 0
        elif key in KEYS_BACK:
            target = f - int(5 * db.fps)
        elif key in KEYS_FWD:
            target = f + int(5 * db.fps)
        elif key in (ord("+"), ord("=")):
            si = min(si + 1, len(SPEEDS) - 1)
        elif key in (ord("-"), ord("_")):
            si = max(si - 1, 0)
        elif ord("1") <= key <= ord("9") and key - ord("0") in db.case_frame:
            target = db.case_frame[key - ord("0")] - int(2 * db.fps)  # 2 s before the case
        if target is not None:
            f, img = seek(target)
        if key != -1:  # any change: restart the clock from the current frame
            clock0, f0 = time.perf_counter(), f
        if paused:
            continue
        want = min(last, f0 + int((time.perf_counter() - clock0) * db.fps * SPEEDS[si]))
        if want <= f:
            if f >= last:
                paused = True  # stop on the last frame
            continue
        if want - f > 2 * db.fps:  # far behind (high speed): jump instead of decoding every frame
            f, img = seek(want)
            continue
        while f < want:
            if f + 1 == want:
                ok, im = cap.read()
                img = im if ok else img
            else:
                cap.grab()
            f += 1
    cv2.destroyAllWindows()


def save_video(db: Dashboard, cap: cv2.VideoCapture, args) -> None:
    import imageio_ffmpeg

    step = max(1, int(round(args.speed)))
    f0 = int(round(args.start * db.fps))
    f1 = db.n_frames if args.end is None else min(db.n_frames, int(round(args.end * db.fps)))
    ow, oh = int(round(W * args.scale / 2)) * 2, int(round(H * args.scale / 2)) * 2
    args.save.parent.mkdir(parents=True, exist_ok=True)
    if args.save.suffix.lower() == ".gif":  # a looping preview that plays inline in a GitHub README
        out_args = ["-vf", f"fps={args.gif_fps},scale={ow}:-1:flags=lanczos,split[a][b];"
                           "[a]palettegen=max_colors=96:stats_mode=diff[p];"
                           "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"]
    else:
        out_args = [*(["-vf", f"scale={ow}:{oh}:flags=area"] if (ow, oh) != (W, H) else []),
                    "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart"]
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", f"{db.fps:.6f}", "-i", "-", *out_args, str(args.save)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    n = 0
    for f in range(f0, f1):
        if (f - f0) % step:
            if not cap.grab():
                break
            continue
        ok, img = cap.read()
        if not ok:
            break
        enc.stdin.write(db.render(f, img, f"{step}x speed").tobytes())
        n += 1
        if n % 500 == 0:
            print(f"  t = {f / db.fps:5.0f} s, {n} frames written")
    enc.stdin.close()
    if enc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    mb = args.save.stat().st_size / 1e6
    print(f"wrote {args.save}: {n} frames, {n / db.fps:.0f} s at {step}x speed, {ow}x{oh}, {mb:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=float, default=0.0, help="start time (s)")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (with --save: whole numbers)")
    ap.add_argument("--window-scale", type=float, default=0.75, help="initial window size vs 1920x1080")
    ap.add_argument("--save", type=Path, help="write an MP4 to this path instead of opening a window")
    ap.add_argument("--end", type=float, help="with --save: end time (s)")
    ap.add_argument("--scale", type=float, default=1.0, help="with --save: output size vs 1920x1080")
    ap.add_argument("--crf", type=int, default=26, help="with --save: H.264 quality, lower is better")
    ap.add_argument("--gif-fps", type=float, default=4.0, help="with --save x.gif: frames per second")
    ap.add_argument("--still", type=float, help="write only the frame at this time (s) as an image")
    ap.add_argument("--still-out", type=Path, default=Path("outputs/results/visualization_still.jpg"))
    ap.add_argument("--queries", type=Path, default=Path("outputs/queries"))
    ap.add_argument("--satellite", type=Path, default=Path("outputs/satellite"))
    ap.add_argument("--results", type=Path, default=Path("outputs/results"))
    args = ap.parse_args()

    db = Dashboard(args)
    cap = cv2.VideoCapture(db.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {db.video}: put the video in data/ (see README)")

    if args.still is not None:
        f = min(int(round(args.still * db.fps)), db.n_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        assert ok, f"cannot read frame {f}"
        args.still_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.still_out), db.render(f, img), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"wrote {args.still_out} (frame {f}, t = {f / db.fps:.1f} s)")
    elif args.save is not None:
        save_video(db, cap, args)
    else:
        play(db, cap, int(round(args.start * db.fps)), args.speed, args.window_scale)


if __name__ == "__main__":
    main()
