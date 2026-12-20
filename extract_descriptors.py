"""Step 3: one global descriptor per satellite tile and per query frame.

Backbone: DINOv2 ViT-g/14 with registers, fp16 ONNX, layer 31 "value" features (prepare_model.py).
Pooling: VLAD with a vocabulary fitted on satellite tiles only (main method), and GeM (baseline).
Queries are rotated north-up with the gimbal heading and resampled to the tiles' metres per pixel,
using the footprint measured from the video (measure_scale.py); only patches that lie fully inside the
frame are pooled. A second query set without the rotation is kept as an ablation.

    python extract_descriptors.py                       # ~20 min on an 8 GB laptop GPU -> data/descriptors/
    python extract_descriptors.py --footprint assumed   # ablation: footprint from an 84 deg FOV at 200 m (~3 min)

The vocabulary and the database depend only on the satellite tiles. If their files exist they are
reused (pass --rebuild-database to recompute them), so a query-only run takes about 3 minutes.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from vpr import geo
from vpr.descriptors import OnnxBackbone, fit_vocabulary, gem, patch_mask, vlad
from vpr.imaging import query_north_up
from vpr.satellite import Mosaic

MODEL = Path("data/models/dinov2-with-registers-giant/layer31_value_fp16.onnx")


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class Progress:
    def __init__(self, name: str, total: int):
        self.name, self.total, self.t0, self.next = name, total, time.perf_counter(), 0.1

    def update(self, done: int) -> None:
        if done / self.total >= self.next or done == self.total:
            dt = time.perf_counter() - self.t0
            print(f"  {self.name}: {done}/{self.total}, {dt:.0f} s, ~{dt / done * (self.total - done):.0f} s left",
                  flush=True)
            self.next = (int(10 * done / self.total) + 1) / 10

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self.t0


def batches(n: int, size: int):
    for i in range(0, n, size):
        yield range(i, min(i + size, n))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--queries", type=Path, default=Path("outputs/queries"))
    ap.add_argument("--satellite", type=Path, default=Path("outputs/satellite"))
    ap.add_argument("--out", type=Path, default=Path("data/descriptors"))
    ap.add_argument("--meta-out", type=Path, default=Path("outputs/descriptors"))
    ap.add_argument("--clusters", type=int, default=32, help="VLAD vocabulary size (AnyLoc's default)")
    ap.add_argument("--vocab-fraction", type=float, default=0.1, help="share of DB tiles used to fit the vocabulary")
    ap.add_argument("--vocab-patches", type=int, default=128, help="patches sampled per vocabulary tile")
    ap.add_argument("--batch", type=int, default=1, help="1 is fastest per image on an 8 GB GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-tiles", type=int, default=0, help="debug: only the first N tiles")
    ap.add_argument("--footprint", choices=("measured", "assumed"), default="measured",
                    help="query scale: measured from the video (main) or from the assumed 84 deg FOV (ablation)")
    ap.add_argument("--rebuild-database", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.meta_out.mkdir(parents=True, exist_ok=True)

    sat = json.loads((args.satellite / "meta.json").read_text())
    tile_m, tile_px = float(sat["tile_m"]), int(sat["tile_px"])
    tiles = read_csv(args.satellite / "db_tiles.csv")
    if args.limit_tiles:
        tiles = tiles[: args.limit_tiles]
    queries = read_csv(args.queries / "queries.csv")
    if args.footprint == "measured":
        scale = read_csv(args.queries / "scale.csv")
        assert [r["query_id"] for r in scale] == [q["query_id"] for q in queries], "re-run measure_scale.py"
        widths = [float(r["footprint_w_m"]) for r in scale]
    else:
        widths = [geo.footprint_size_m(float(q["rel_alt"]))[0] for q in queries]
    prefix = "query" if args.footprint == "measured" else "query_fov84"
    meta_path = args.meta_out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    mosaic = Mosaic.load(Path(sat["mosaic"]["path"]))
    net = OnnxBackbone(args.model)
    print(f"model {args.model.name}: input {net.input_dtype.__name__}, {len(tiles)} tiles, {len(queries)} queries")

    def tile_rgb(i: int) -> np.ndarray:
        t = tiles[i]
        return mosaic.crop(float(t["lat"]), float(t["lon"]), tile_m, tile_px)[:, :, ::-1]

    timings = {}

    db_files = [args.out / n for n in ("vocabulary.npy", "db_vlad.npy", "db_gem.npy")]
    if all(f.exists() for f in db_files) and not args.rebuild_database and not args.limit_tiles:
        centres = np.load(db_files[0])
        print(f"reusing the vocabulary and database descriptors in {args.out}")
    else:
        # 1. Vocabulary: cluster patch features from a random subset of satellite tiles (never queries).
        rng = np.random.default_rng(args.seed)
        n_vocab = max(args.clusters, int(round(args.vocab_fraction * len(tiles))))
        vocab_ids = np.sort(rng.choice(len(tiles), n_vocab, replace=False))
        samples = []
        prog = Progress("vocabulary tiles", n_vocab)
        for b in batches(n_vocab, args.batch):
            feats = net(np.stack([tile_rgb(int(vocab_ids[j])) for j in b]))
            for f in feats:
                samples.append(f[rng.choice(len(f), args.vocab_patches, replace=False)])
            prog.update(b.stop)
        samples = np.concatenate(samples)
        t = time.perf_counter()
        centres = fit_vocabulary(samples, args.clusters, seed=args.seed)
        timings["vocabulary_s"] = round(prog.seconds + time.perf_counter() - t, 1)
        sizes = np.bincount((samples / np.linalg.norm(samples, axis=1, keepdims=True) @ centres.T).argmax(1),
                            minlength=args.clusters)
        np.save(args.out / "vocabulary.npy", centres)
        print(f"vocabulary: {len(samples)} patches from {n_vocab} tiles; cluster sizes {sizes.min()}-{sizes.max()}")

        # 2. Database tiles.
        d = len(centres) * centres.shape[1]
        db_vlad = np.zeros((len(tiles), d), np.float16)
        db_gem = np.zeros((len(tiles), centres.shape[1]), np.float32)
        prog = Progress("database tiles", len(tiles))
        for b in batches(len(tiles), args.batch):
            feats = net(np.stack([tile_rgb(i) for i in b]))
            for i, f in zip(b, feats):
                db_vlad[i] = vlad(f, centres)
                db_gem[i] = gem(f)
            prog.update(b.stop)
        timings["database_s"] = round(prog.seconds, 1)
        np.save(args.out / "db_vlad.npy", db_vlad)
        np.save(args.out / "db_gem.npy", db_gem)

        meta["vlad"] = {"clusters": args.clusters, "dim": len(centres) * centres.shape[1], "vocabulary_tiles": n_vocab,
                        "vocabulary_patches": int(len(samples)), "cluster_sizes": [int(s) for s in sizes],
                        "fitted_on": "satellite tiles only", "seed": args.seed}
    d = len(centres) * centres.shape[1]

    # 3. Queries, north-up (main) and as recorded (ablation).
    valid_patches = {}
    for rotate, tag in ((True, prefix), (False, f"{prefix}_norot")):
        q_vlad = np.zeros((len(queries), d), np.float16)
        q_gem = np.zeros((len(queries), centres.shape[1]), np.float32)
        counts = np.zeros(len(queries), int)
        prog = Progress(tag, len(queries))
        for b in batches(len(queries), args.batch):
            imgs, masks = [], []
            for i in b:
                q = queries[i]
                frame = cv2.imread(q["image"], cv2.IMREAD_COLOR)
                if frame is None:
                    raise FileNotFoundError(f"{q['image']}: run sample_frames.py first")
                canvas, mask = query_north_up(frame, float(q["yaw"]), widths[i], tile_m, tile_px, rotate=rotate)
                imgs.append(canvas[:, :, ::-1])
                masks.append(patch_mask(mask))
            feats = net(np.stack(imgs))
            for i, f, m in zip(b, feats, masks):
                q_vlad[i] = vlad(f, centres, m)
                q_gem[i] = gem(f, m)
                counts[i] = int(m.sum())
            prog.update(b.stop)
        timings[f"{tag}_s"] = round(prog.seconds, 1)
        valid_patches[tag] = {"min": int(counts.min()), "median": int(np.median(counts)), "max": int(counts.max()),
                              "of": int(len(f))}
        np.save(args.out / f"{tag}_vlad.npy", q_vlad)
        np.save(args.out / f"{tag}_gem.npy", q_gem)

    model_info = json.loads((args.model.parent / "model_info.json").read_text())
    meta.update({
        "model": {"repo": model_info["repo"], "revision": model_info["revision"], "layer": model_info["layer"],
                  "facet": "value", "tensor": model_info["tensor"], "precision": "fp16",
                  "prefix_tokens_dropped": net.prefix_tokens, "runtime": "onnxruntime CUDAExecutionProvider"},
        "input_px": tile_px, "patch_grid": [tile_px // 14, tile_px // 14],
        "gem": {"p": 3.0, "dim": int(centres.shape[1])},
        "n_tiles": len(tiles), "n_queries": len(queries), "batch": args.batch,
    })
    meta.setdefault("query_valid_patches", {}).update(valid_patches)
    meta.setdefault("timings", {}).update(timings)
    meta.setdefault("query_footprint", {})[prefix] = (
        "measured from frame-to-frame motion (outputs/queries/scale.csv)" if args.footprint == "measured"
        else "assumed: 84 deg diagonal FOV at the SRT altitude above takeoff")
    meta["files"] = sorted(p.name for p in args.out.glob("*.npy"))
    (args.meta_out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
