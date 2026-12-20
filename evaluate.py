"""Step 4: retrieval results against the GPS position, with honest uncertainty.

A tile counts as correct if its centre is within T metres of the query's GPS position (T = 25, 50,
100 m; 50 m is the headline). Recall@k = share of queries with a correct tile among the top k.
Confidence intervals resample blocks of consecutive queries, each about one frame length along the
track, because neighbouring 1 fps frames overlap ~90% and are not independent tests.

    python evaluate.py    # needs data/descriptors/ (extract_descriptors.py); writes outputs/results/
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from vpr import geo, satellite

METHODS = {  # name -> (query descriptors, database descriptors, label)
    "vlad": ("query_vlad", "db_vlad", "VLAD (main): north-up, measured footprint"),
    "gem": ("query_gem", "db_gem", "GeM: north-up, measured footprint"),
    "vlad_fov84": ("query_fov84_vlad", "db_vlad", "VLAD: north-up, assumed footprint (84° FOV at 200 m)"),
    "vlad_norot": ("query_norot_vlad", "db_vlad", "VLAD: not rotated, measured footprint"),
}
KS = (1, 5, 10)
THRESHOLDS_M = (25.0, 50.0, 100.0)
HEADLINE_M = 50.0
INK, INK2, LEG, OTHER, BAD = "#191919", "#666666", "#257de0", "#8c8c8c", "#f2a600"


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def col(rows: list[dict], key: str, dtype=float) -> np.ndarray:
    return np.array([dtype(r[key]) for r in rows])


def ranking(q: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cosine similarity to every tile (descriptors are unit-norm); tiles best first; sorted similarities."""
    sim = q.astype(np.float32) @ d.astype(np.float32).T
    order = np.argsort(-sim, axis=1, kind="stable")
    return sim, order, np.take_along_axis(sim, order, axis=1)


class TileGrid:
    """The regular grid of tile centres, for sub-tile refinement of the top-1 position."""

    def __init__(self, txy: np.ndarray):
        xs, ys = np.unique(txy[:, 0]), np.unique(txy[:, 1])
        self.col, self.row = np.searchsorted(xs, txy[:, 0]), np.searchsorted(ys, txy[:, 1])
        self.ids = np.full((len(ys), len(xs)), -1)
        self.ids[self.row, self.col] = np.arange(len(txy))
        self.stride = float(np.median(np.diff(xs)))
        self.txy = txy

    def refine(self, sim: np.ndarray, t: int) -> np.ndarray:
        """Peak of a parabola through the top-1 tile's similarity and its east-west and north-south
        neighbours. Similarity changes smoothly between tiles because neighbouring tiles overlap by 89%."""
        r, c = self.row[t], self.col[t]
        pos = self.txy[t].astype(float).copy()
        if not (0 < r < self.ids.shape[0] - 1 and 0 < c < self.ids.shape[1] - 1):
            return pos
        for k, (dr, dc) in enumerate(((0, 1), (1, 0))):  # k = 0: east (columns), k = 1: north (rows)
            lo, hi = sim[self.ids[r - dr, c - dc]], sim[self.ids[r + dr, c + dc]]
            den = lo - 2 * sim[t] + hi
            if den < 0:
                pos[k] += float(np.clip(0.5 * (lo - hi) / den, -0.5, 0.5)) * self.stride
        return pos


def fit_offset(res: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """Least squares for res_i = b + dt * vel_i: a fixed map offset b (east, north) plus a time offset dt.
    The legs alternate direction, so the two are separable: b stays put, dt * vel flips with the heading."""
    a = np.zeros((2 * len(res), 3))
    a[0::2, 0], a[1::2, 1] = 1, 1
    a[0::2, 2], a[1::2, 2] = vel[:, 0], vel[:, 1]
    return np.linalg.lstsq(a, res.reshape(-1), rcond=None)[0]


def block_ci(values: np.ndarray, block: int, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """95% interval of the mean, resampling blocks of consecutive queries."""
    blocks = [values[i:i + block] for i in range(0, len(values), block)]
    rng = np.random.default_rng(seed)
    means = [np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]).mean()
             for _ in range(n_boot)]
    return [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--descriptors", type=Path, default=Path("data/descriptors"))
    ap.add_argument("--queries", type=Path, default=Path("outputs/queries"))
    ap.add_argument("--satellite", type=Path, default=Path("outputs/satellite"))
    ap.add_argument("--out", type=Path, default=Path("outputs/results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    queries = read_csv(args.queries / "queries.csv")
    tiles = read_csv(args.satellite / "db_tiles.csv")
    meta_q = json.loads((args.queries / "meta.json").read_text())
    qxy = np.stack([col(queries, "x_m"), col(queries, "y_m")], 1)
    txy = np.stack([col(tiles, "x_m"), col(tiles, "y_m")], 1)
    phase = np.array([q["phase"] for q in queries])
    leg = col(queries, "leg", int)
    dist = np.linalg.norm(qxy[:, None] - txy[None], axis=2)  # query x tile, metres
    # Every query has at least one tile within the smallest threshold, so all queries are answerable.
    assert dist.min(1).max() <= min(THRESHOLDS_M), dist.min(1).max()

    # Course over ground at each query (for along/cross-track residuals), from the full telemetry.
    tel = read_csv(args.queries / "telemetry.csv")
    txy_all = np.stack([col(tel, "x_m"), col(tel, "y_m")], 1)
    fi = col(queries, "frame_idx", int)
    a, b = np.clip(fi - 15, 0, len(tel) - 1), np.clip(fi + 15, 0, len(tel) - 1)
    course = txy_all[b] - txy_all[a]
    moved = np.linalg.norm(course, axis=1)
    yaw = np.radians(col(queries, "yaw"))
    course = np.where((moved > 2.0)[:, None], course / np.maximum(moved, 1e-9)[:, None],
                      np.stack([np.sin(yaw), np.cos(yaw)], 1))  # hovering: use the gimbal heading
    right = np.stack([course[:, 1], -course[:, 0]], 1)

    # About one frame length along the track per block: measured footprint height / median step.
    fh = json.loads((args.queries / "scale.json").read_text())["measured_footprint_w_m_median"] * 9 / 16
    block = max(1, int(round(fh / meta_q["median_step_between_queries_m"])))
    subsets = {"all": np.ones(len(queries), bool), "leg": phase == "leg", "connector": phase == "connector",
               "turn": phase == "turn", **{f"leg {k}": leg == k for k in range(1, leg.max() + 1)}}

    results, per_query = {}, {}
    for name, (qf, df, label) in METHODS.items():
        if name not in ("vlad", "gem") and not (args.descriptors / f"{qf}.npy").exists():
            print(f"skipping {name}: {qf}.npy not found (see README, How to run)")
            continue
        q = np.load(args.descriptors / f"{qf}.npy")
        d = np.load(args.descriptors / f"{df}.npy")
        sim, order, sims = ranking(q, d)
        if name == "vlad":
            sim_main = sim
        top_dist = np.take_along_axis(dist, order[:, :max(KS)], axis=1)
        correct = np.take_along_axis(dist, order, axis=1) <= HEADLINE_M
        pos_rank = np.where(correct.any(1), correct.argmax(1) + 1, -1)  # -1: no correct tile at all
        r = {"label": label, "recall": {}, "ci95": {}, "top1_error_m": {}}
        for s, m in subsets.items():
            r["recall"][s] = {f"R@{k} {t:.0f}m": round(float((top_dist[m, :k] <= t).any(1).mean()), 3)
                              for t in THRESHOLDS_M for k in KS}
            r["recall"][s]["n"] = int(m.sum())
            e = top_dist[m, 0]
            r["top1_error_m"][s] = {"median": round(float(np.median(e)), 1), "p90": round(float(np.percentile(e, 90)), 1)}
        for s in ("all", "leg"):
            m = subsets[s]
            r["ci95"][s] = {f"R@{k} {HEADLINE_M:.0f}m": block_ci((top_dist[m, :k] <= HEADLINE_M).any(1).astype(float), block)
                            for k in KS}
        r["median_rank_of_first_correct"] = int(np.median(pos_rank))
        results[name] = r
        per_query[name] = (order, sims, top_dist, pos_rank)

    # Vision position: the top-1 tile centre, refined between grid points.
    order, sims, top_dist, pos_rank = per_query["vlad"]
    grid = TileGrid(txy)
    vision = np.stack([grid.refine(sim_main[i], order[i, 0]) for i in range(len(queries))])
    residual = vision - qxy  # vision minus GPS, east/north metres

    # Disagreement model on survey-leg queries whose match is plausibly right (within 100 m of GPS):
    # residual = fixed map offset (imagery georegistration) + time offset x velocity (video/SRT sync).
    speed = col(queries, "speed_mps")
    vel = course * speed[:, None]
    inl = (phase == "leg") & (np.linalg.norm(residual, axis=1) <= 100)
    offset = {"queries_used": int(inl.sum()), "note": "too few plausible matches to fit"}
    if inl.sum() >= 3 * block:
        sol = fit_offset(residual[inl], vel[inl])
        idx = np.flatnonzero(inl)
        blocks = [idx[j:j + block] for j in range(0, len(idx), block)]
        rng = np.random.default_rng(0)
        boot = np.array([fit_offset(residual[np.concatenate(bs)], vel[np.concatenate(bs)])
                         for bs in ([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))] for _ in range(2000))])
        lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
        fit_rms = float(np.sqrt(np.mean(np.sum((residual[inl] - sol[:2] - sol[2] * vel[inl]) ** 2, axis=1))))
        offset = {
            "queries_used": int(inl.sum()), "rule": "survey leg and refined vision position within 100 m of GPS",
            "map_offset_east_m": [round(float(sol[0]), 1), round(float(lo[0]), 1), round(float(hi[0]), 1)],
            "map_offset_north_m": [round(float(sol[1]), 1), round(float(lo[1]), 1), round(float(hi[1]), 1)],
            "time_offset_s": [round(float(sol[2]), 2), round(float(lo[2]), 2), round(float(hi[2]), 2)],
            "residual_rms_after_fit_m": round(fit_rms, 1),
            "residual_rms_before_fit_m": round(float(np.sqrt(np.mean(np.sum(residual[inl] ** 2, axis=1)))), 1),
            "per_leg": {},
        }
        for k in range(1, leg.max() + 1):
            m = inl & (leg == k)
            if m.any():
                offset["per_leg"][f"leg {k}"] = {
                    "n": int(m.sum()), "heading_deg": round(float(np.degrees(np.arctan2(*course[m].mean(0)))) % 360, 0),
                    "east_m": round(float(residual[m, 0].mean()), 1), "north_m": round(float(residual[m, 1].mean()), 1),
                    "along_track_m": round(float(np.mean(np.sum(residual[m] * course[m], 1))), 1),
                    "cross_track_m": round(float(np.mean(np.sum(residual[m] * right[m], 1))), 1)}


    # Per-query table for the main method, with the other methods' top-1 errors next to it.
    rows = []
    for i, qq in enumerate(queries):
        t1 = order[i, 0]
        res = residual[i]
        # Similarity margin: best tile minus the best tile more than 100 m from the top-1 tile.
        far = np.linalg.norm(txy[order[i]] - txy[t1], axis=1) > 100
        rows.append({
            "query_id": qq["query_id"], "t_video": qq["t_video"], "phase": qq["phase"], "leg": qq["leg"],
            "x_m": qq["x_m"], "y_m": qq["y_m"], "yaw": qq["yaw"],
            "top1_tile": int(t1), "top1_x_m": f"{txy[t1, 0]:.1f}", "top1_y_m": f"{txy[t1, 1]:.1f}",
            "top1_err_m": f"{top_dist[i, 0]:.1f}",
            "vision_x_m": f"{vision[i, 0]:.1f}", "vision_y_m": f"{vision[i, 1]:.1f}",
            "vision_err_m": f"{np.linalg.norm(res):.1f}",
            "along_track_m": f"{res @ course[i]:.1f}", "cross_track_m": f"{res @ right[i]:.1f}",
            "top1_sim": f"{sims[i, 0]:.4f}", "margin": f"{sims[i, 0] - sims[i][far][0]:.4f}",
            "rank_first_correct_50m": int(pos_rank[i]),
            **{f"{n}_top1_err_m": f"{per_query[n][2][i, 0]:.1f}" for n in per_query if n != "vlad"},
        })
    write_csv(args.out / "per_query.csv", rows)
    out = {"positive_if_within_m": HEADLINE_M, "thresholds_m": list(THRESHOLDS_M), "ks": list(KS),
           "bootstrap_block_queries": block, "n_queries": len(queries), "n_tiles": len(tiles), "methods": results,
           "vision_minus_gps": offset}
    (args.out / "metrics.json").write_text(json.dumps(out, indent=2))

    # Console summary in README-ready markdown.
    print(f"block bootstrap: {block} queries per block\n")
    print("| Method | Queries | R@1 50 m | R@5 50 m | R@10 50 m | R@1 25 m | R@1 100 m | top-1 error, median |")
    print("|---|---|---|---|---|---|---|---|")
    for name, r in results.items():
        for s in ("all", "leg", "connector", "turn"):
            x = r["recall"][s]
            ci = r["ci95"].get(s, {}).get("R@1 50m")
            ci_s = f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
            print(f"| {r['label']} | {s} ({x['n']}) | {x['R@1 50m']:.2f}{ci_s} | {x['R@5 50m']:.2f} | "
                  f"{x['R@10 50m']:.2f} | {x['R@1 25m']:.2f} | {x['R@1 100m']:.2f} | "
                  f"{r['top1_error_m'][s]['median']:.0f} m |")
    print("\nper leg, VLAD R@1 50 m:", {s: results["vlad"]["recall"][s]["R@1 50m"] for s in subsets if s.startswith("leg ")})
    print("\nvision minus GPS (value, 95% CI):", json.dumps(offset, indent=1))

    plot_errors(args.out / "top1_error_over_time.png", queries, results, per_query)
    plot_map(args.out / "predictions_map.png", queries, txy, qxy, per_query["vlad"][0][:, 0],
             per_query["vlad"][2][:, 0], args.satellite, meta_q)


def plot_errors(path: Path, queries, results, per_query) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = col(queries, "t_video")
    phase = np.array([q["phase"] for q in queries])
    err = per_query["vlad"][2][:, 0]
    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=130)
    for p, c, lab in (("leg", LEG, "survey leg"), ("other", OTHER, "turn / connector")):
        m = phase == "leg" if p == "leg" else phase != "leg"
        ax.scatter(t[m], np.maximum(err[m], 1), s=12, color=c, label=lab, linewidths=0)
    ax.axhline(HEADLINE_M, color=INK2, lw=1, ls="--")
    ax.text(t.max(), HEADLINE_M * 1.08, f"{HEADLINE_M:.0f} m", color=INK2, fontsize=8, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_xlabel("video time (s)", color=INK2)
    ax.set_ylabel("top-1 tile distance from GPS (m)", color=INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    r = results["vlad"]["recall"]["all"]["R@1 50m"]
    ax.set_title(f"VLAD top-1 error per query (R@1 at 50 m = {r:.2f})", color=INK, fontsize=11, loc="left")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_map(path: Path, queries, txy, qxy, top1, err, sat_dir: Path, meta_q) -> None:
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sat = json.loads((sat_dir / "meta.json").read_text())
    mosaic = satellite.Mosaic.load(Path(sat["mosaic"]["path"]))
    frame = geo.LocalFrame(**meta_q["origin"])
    h, w = mosaic.image.shape[:2]
    lon_l, lat_t = satellite.pixel_to_lonlat(mosaic.origin_px[0], mosaic.origin_px[1], mosaic.zoom)
    lon_r, lat_b = satellite.pixel_to_lonlat(mosaic.origin_px[0] + w, mosaic.origin_px[1] + h, mosaic.zoom)
    (xl, xr), (yt, yb) = frame.to_xy([lat_t, lat_b], [lon_l, lon_r])
    small = cv2.resize(mosaic.image, (w // 3, h // 3), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    small = (0.55 * small + 0.45 * 255).astype(np.uint8)  # wash out so the marks read

    ok = err <= HEADLINE_M
    fig, ax = plt.subplots(figsize=(10, 10), dpi=130)
    ax.imshow(small, extent=[xl, xr, yb, yt])
    ax.plot(qxy[:, 0], qxy[:, 1], color=INK2, lw=1, label="GPS track (queries)")
    for i in np.flatnonzero(~ok):
        ax.plot([qxy[i, 0], txy[top1[i], 0]], [qxy[i, 1], txy[top1[i], 1]], color=BAD, lw=0.6, alpha=0.7)
    ax.scatter(txy[top1[ok], 0], txy[top1[ok], 1], s=14, color=LEG, linewidths=0,
               label=f"top-1 tile within {HEADLINE_M:.0f} m ({ok.sum()})")
    ax.scatter(txy[top1[~ok], 0], txy[top1[~ok], 1], s=14, color=BAD, linewidths=0,
               label=f"top-1 tile farther away ({(~ok).sum()}), line to its query")
    ax.set_xlim(xl, xr)
    ax.set_ylim(yb, yt)
    ax.set_xlabel("east (m)", color=INK2)
    ax.set_ylabel("north (m)", color=INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_title("Where VLAD puts each query (top-1 tile centre)", color=INK, fontsize=11, loc="left")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
