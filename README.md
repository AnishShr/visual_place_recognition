# Visual place recognition: drone frames to satellite tiles

Each nadir frame of one Mavic flight is matched against a database of satellite tiles with a
training-free, AnyLoc-style descriptor (DINOv2 + VLAD). Then the analysis asks where vision and GPS
disagree, and why.

**In one line:** the system finds the right neighbourhood for most frames (R@5 = 0.75), but rarely the
exact tile (R@1 = 0.41, counting a match as correct within 50 m of GPS). Where a frame can be registered
precisely, GPS agrees with the imagery to ~5 m, so the large errors are vision errors. They come from
overlapping tiles, the August-vs-October season gap, featureless grassland and repeated village
structure (section 5).

## System architecture

```mermaid
flowchart LR
  vid[/"Drone video + SRT"/] --> s1["1 · sample_frames<br>1 fps: 348 frames + GPS"]
  esri[/"Esri Wayback<br>Maxar, Aug 2024"/] ---> s2["2 · build_satellite_db<br>mosaic + 4,352 tiles"]
  hf[/"Hugging Face<br>DINOv2 ViT-g ONNX"/] ---> s3a["3a · prepare_model<br>cut at layer 31"]
  s1 -- frames --> s1b["1b · measure_scale<br>footprint from motion"]
  s1 --> s2

  subgraph retrieval ["Retrieval (~50 m)"]
    s3b["3b · extract_descriptors<br>DINOv2 + VLAD (GPU)"]
    s4["4 · evaluate<br>cosine top-k vs GPS"]
    s5["5 · failure_cases<br>7 cases by rule"]
    s3b -- vectors --> s4 -- per_query.csv --> s5
  end

  subgraph referee ["Referee (~5 m)"]
    s5b["5b · register_check<br>SIFT + ORB vs satellite<br>at GPS, no model"]
  end

  s1b -- frames + footprint --> s3b
  s2 -- tiles --> s3b
  s3a -- model --> s3b
  s1b -- frames + footprint --> s5b
  s2 -- mosaic --> s5b
  s4 --> viz["visualize<br>live viewer, GIF or MP4"]
  s5 -- cases --> viz
```

Steps 1–3a prepare the inputs once. **Retrieval** (3b–5) describes frames and tiles with the same DINOv2 +
VLAD descriptor, ranks tiles by cosine similarity and scores the top-k against GPS. It places a frame to
~50 m. The **referee** (5b) uses neither the model nor the retrieval results. It registers each frame
against the satellite at its GPS position with SIFT + ORB, to ~5 m, which tells vision errors from GPS
errors (section 5). All positions are in metres east/north of a local origin, so a GPS fix and a tile
centre compare directly.

**One frame through the pipeline** (query 84, failure case 1):
1. `sample_frames`: frame 2,517 at t = 84 s on leg 2, heading 140.5°, with its own GPS fix.
2. `measure_scale`: its footprint is 353 × 199 m.
3. `extract_descriptors`: rotated north-up, scaled to the tiles' 0.59 m/px, turned into one VLAD vector.
4. `evaluate`: the top-1 tile is 1,220 m to the north-east. The correct tile ranks 20th, and the score gap
   is 0.005, so the system was unsure.
5. `register_check`: matched at its GPS position, it registers 9.4 m from GPS and 0.8° off. GPS is right,
   so vision failed.
6. `failure_cases`: picked as case 1 by the rule "largest top-1 error on a survey leg". Its neighbours are
   103 m and 202 m off, so a motion prior or geometric re-ranking would remove it (section 6).

## Data and how to run

| | |
|---|---|
| Video | 1920×1080, 29.97 fps, 347 s. The `.srt` has one record per frame: lat/lon, altitude above takeoff, gimbal yaw/pitch |
| Camera | nadir (pitch −89.9° to −90°), ~200 m above the **takeoff point** |
| Track | near Chernivtsi, ~1.0 × 0.9 km; 4.8 km at ~15 m/s; 5 survey legs alternating heading ~320°/140° |

- The SRT clock reads 23:40 on footage shot in daylight, so it is ignored. Time comes from the frame index.
- GPS is a reference, not ground truth. Section 5 measures how good it is.

![Flight track](outputs/queries/track.png)

### Setup

**Requirements:** Linux and ~10 GB of disk. Step 3 needs an NVIDIA GPU (~8 GB) whose driver supports
CUDA 13 (`nvidia-smi` shows "CUDA Version: 13.x" or higher). No CUDA toolkit is needed: the env
installs the CUDA libraries. Everything else runs on the CPU. Tested on an RTX 5060 Laptop GPU.

```bash
# conda, if missing (Miniforge)
curl -LO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b && ~/miniforge3/bin/conda init bash && exec bash

git clone https://github.com/AnishShr/visual_place_recognition.git && cd visual_place_recognition
mkdir -p data && cp /path/to/dji_20241003234052_0001_s.mp4 /path/to/dji_20241003234052_0001_s.srt data/
conda env create -f environment.yml && conda activate vpr     # ~3 min, ~4 GB
```

If another tool sets `PYTHONPATH` (ROS does), run `unset PYTHONPATH` first.

### Run

```bash
python sample_frames.py                       # 1:  1 fps frames + telemetry          (~20 s)
python measure_scale.py                       # 1b: footprint per frame, from motion  (~20 s)
python build_satellite_db.py                  # 2:  Esri Wayback mosaic + tile grid   (downloads once)
python prepare_model.py                       # 3a: DINOv2 ONNX (2.3 GB, once), cut at layer 31
python extract_descriptors.py                 # 3b: tiles + queries on the GPU        (~20 min)
python extract_descriptors.py --footprint assumed   # ablation: assumed footprint     (~3 min)
python evaluate.py                            # 4:  metrics, per-query table, figures (~5 s)
python failure_cases.py                       # 5:  rule-based failure cases          (~10 s)
python register_check.py                      # 5b: SIFT + ORB registration vs GPS    (~1.5 min)
python visualize.py                           # live window: footage, GPS and VPR on a map
```

**Expected output:**
- `evaluate.py` prints R@1 0.41, R@5 0.75, R@10 0.86 for the main method.
- `register_check.py` prints 244/348 frames registered.

Different CUDA library versions can flip a few near-tie queries.

**To only watch the visualization** (no GPU): `outputs/` already holds the results, so run
`sample_frames.py` and `build_satellite_db.py`, then `visualize.py`.

The code is in `vpr/` (telemetry, geometry, satellite, imaging, descriptors) and the step scripts. Small
results are in `outputs/`, which is tracked. Frames, imagery, the model and descriptors go in `data/`,
which is git-ignored.

## 1. Frame sampling

**1 fps, 348 frames.** Each frame takes its position, altitude and heading from its own SRT record, matched
by frame index, so no time interpolation is needed. Why 1 fps is enough:

- **No gaps.** Samples are 14.9 m apart (median), and a frame covers ~190 m along the track, so
  consecutive frames overlap by ~92%.
- **More would not help.** The tiles are 35 m apart and a match counts within 50 m. A higher rate adds
  only near-duplicates.
- **No duplicates from hovering.** Only 3 s of the flight is below 5 m/s.

The queries split into 260 on survey legs (per leg: 57, 61, 53, 52, 37), 38 on connectors and 50 in turns
(heading changing faster than 5°/s). **They are not 348 independent tests.** There are only ~25
non-overlapping views along the track, and adjacent legs (100–150 m apart) share half or more of each
frame. Confidence intervals therefore resample **blocks of 13 consecutive queries** (one frame length).

**The frame footprint is measured, not assumed.** The first version assumed a Mavic 3-class camera (84°
FOV), giving 288 × 162 m at 200 m. A failure case showed that was wrong: in the takeoff frame, the quarry
sat at the frame edge although it lies outside that footprint. The SRT altitude is measured from
takeoff, not from the ground. `measure_scale.py` measures the footprint from the video: the image moves
some number of pixels between consecutive frames while GPS says the drone moved some number of metres.
This uses no satellite imagery and no retrieval result, and GPS only as distance over 1 s.

| | leg 1 (east) | leg 2 | leg 3 | leg 4 | leg 5 (west) |
|---|---|---|---|---|---|
| Footprint width | 311 m | 319 m | 337 m | 356 m | 357 m |
| vs. assumed 288 m | 1.08× | 1.11× | 1.17× | 1.24× | 1.24× |

![Measured footprint](outputs/queries/scale.png)

The footprint grows from ~288 m at the south-east ends of the legs to ~360 m at the north-west ends, in
both flight directions. So it follows the ground: the terrain falls ~45 m towards the village.
Registration against the satellite confirms it independently (scale 1.00 relative to the measured
footprint, section 5).

## 2. Satellite database

**Source: Esri World Imagery through the Wayback archive** (© Esri, Maxar, Earthstar Geographics). The
archive keeps every past version of the basemap. Esri's metadata lists four captures here (2020, 2021,
2023, 2024). The build takes the one closest to the flight: **Maxar WorldView-3, 2024-08-16, 48 days
before the flight**. Its source resolution is 0.31 m, resampled by Esri to 0.6 m, with a stated accuracy
of 5 m. It is downloaded at zoom 18 (0.40 m/px), and the same capture covers the whole area.

Rejected sources:
- **Sentinel-2:** at 10 m/px a frame is ~34 pixels wide.
- **Google:** its terms forbid bulk download.

The capture is from August and the flight from October, so there is a season gap. This turns out to be
a major failure source.

**Area:** the flown area plus a **500 m ring of similar terrain** (2.2 × 2.4 km). Without the ring,
retrieval only chooses among places the drone flew over, which is artificially easy.

| Tiling | Value | Why |
|---|---|---|
| Size | 330 m square | the diagonal of the assumed frame, so a rotated frame fits (the measured frame is larger; see Limitations) |
| Resolution | 0.59 m/px, 560 px | 560 = 40 DINOv2 patches; queries are resampled to the same m/px |
| Spacing | 35 m, 4,352 tiles | every GPS point is ≤ 25 m from a tile centre, so every query has a correct tile |
| Orientation | north-up | queries are rotated north-up with the gimbal heading |

![Database area](outputs/satellite/overview.png)

`outputs/satellite/alignment_check.png` overlays one north-up frame per leg on the satellite at its GPS
position. It already shows the season gap: fields changed colour between August and October.

## 3. Method

The pipeline is AnyLoc-style, written here rather than taken from the AnyLoc repository:

- **Backbone:** DINOv2 ViT-g/14 with registers, from the pre-exported fp16 ONNX
  (`onnx-community/dinov2-with-registers-giant`, pinned and SHA-256 checked). AnyLoc's original ViT-g has
  no ONNX export.
- **Features:** the "value" features of layer 31 of 40, AnyLoc's choice for aerial imagery. The ONNX
  graph is cut at that tensor, so the last layers never run. A 560 px input gives 40 × 40 patches of
  1,536 dimensions. It runs at 174 ms per image, and fp16 matches the CPU (cosine ≥ 0.9998).
- **Query:** resampled to 0.59 m/px using its measured footprint, rotated north-up, and centred on a
  330 m canvas. Only patches entirely inside the frame are pooled (a median of 869 of 1,600).
- **VLAD:** 32 clusters from spherical k-means on patches of 10% of the **satellite tiles only**.
  Assignment is hard, with intra-normalisation, giving 49,152 dimensions.
- **Baseline:** GeM (p = 3).
- **Ablations:** no north-up rotation; the assumed 84° footprint.
- **Retrieval:** exhaustive cosine similarity over all tiles.

**Scoring and leakage.**
- A tile is correct if its centre is within 50 m of the query's GPS position; 25 m and 100 m are also
  reported.
- The database is satellite imagery, so no query frame or near-duplicate is in it.
- Nothing is fitted on the queries. Layer, clusters, tile size and spacing were fixed in advance.
- The only change made after seeing results, the measured footprint, comes from video and telemetry,
  not from scores. Both versions are reported.

## 4. Retrieval results

R@k = share of queries with a correct tile in the top k. Brackets give 95% block-bootstrap intervals.

| Variant | Queries | R@1 50 m | R@5 | R@10 | R@1 25 m | R@1 100 m | Median error |
|---|---|---|---|---|---|---|---|
| Random guess | all | 0.0015 | 0.008 | 0.015 | 0.0004 | 0.006 | |
| **VLAD (main)** | all (348) | **0.41** [0.31, 0.51] | 0.75 | 0.86 | 0.16 | 0.74 | 60 m |
| VLAD | survey legs (260) | 0.46 [0.34, 0.58] | 0.76 | 0.87 | 0.18 | 0.76 | 55 m |
| VLAD | turns (50) | 0.16 | 0.62 | 0.82 | 0.10 | 0.68 | 73 m |
| GeM | all | 0.43 [0.32, 0.55] | 0.73 | 0.86 | 0.17 | 0.77 | 58 m |
| VLAD, assumed footprint | all | 0.39 [0.30, 0.49] | 0.73 | 0.86 | 0.12 | 0.74 | 62 m |
| VLAD, not rotated | all | 0.26 [0.19, 0.34] | 0.55 | 0.68 | 0.08 | 0.56 | 87 m |

R@1 at 50 m per leg: 0.35, 0.36, 0.55, 0.58, 0.51. Legs 1–2 are over grassland in the east; legs 3–5 are
over the village and fields in the west.

- **Right neighbourhood, wrong tile.** Only 7% of top-1 tiles are more than 200 m off, but 115 queries
  are 50–100 m off. For 118 queries the correct tile is ranked 2nd to 5th. Neighbouring tiles overlap by
  89%, so their descriptors barely differ.
- **North-up rotation matters most** (0.41 vs 0.26). DINOv2 features are not rotation-invariant.
- **The measured footprint helps a little** (0.39 → 0.41, and 0.12 → 0.16 at 25 m), inside the noise. The
  scale error was real but not the main limit.
- **VLAD ≈ GeM.** With a strong backbone and one scale, pooling is not the bottleneck.
- **Errors come in runs and depend on the ground.** Grassland legs score 0.35; legs with structure score
  0.51–0.58.
- **The score gap is a confidence signal.** The gap between the top-1 tile and the best tile more than
  100 m away has a median of 0.015 for correct queries and 0.007 for wrong ones.

![Top-1 error over time](outputs/results/top1_error_over_time.png)

![Where each query is placed](outputs/results/predictions_map.png)

**Visualization.** `python visualize.py` opens a window that plays the flight:
- **left:** the footage, and below it the error-over-time chart with a cursor;
- **right:** the satellite map with the GPS track, the camera footprint and every VPR estimate so far,
  with a line from GPS to the current estimate (the disagreement);
- **below the map:** the current query as the model sees it, its top-1 tile, and the satellite at GPS.

VPR runs once per second, so the estimate updates once per second. Keys: space pause, ← → 5 s, + −
speed, 1–7 jump to a failure case, q quit.

![The whole flight at 12× speed: footage, GPS track, VPR estimates and error chart](outputs/results/visualization_preview.gif)

The preview above loops the whole flight at 12× speed (made with `--save
outputs/results/visualization_preview.gif --speed 12 --scale 0.375`). The full-resolution recording at
2× speed is [`outputs/results/visualization.mp4`](outputs/results/visualization.mp4) (174 s, 23 MB,
made with `--save outputs/results/visualization.mp4 --speed 2 --crf 28`).

## 5. Failure and disagreement cases

### Is it vision or GPS?

Retrieval places a frame only to within ~50 m, too coarse to judge GPS. `register_check.py` matches each
north-up frame directly to the satellite around its GPS position and fits rotation, scale and shift
with RANSAC. A fit is accepted only if it is plausible: at least 12 inliers, scale 0.8–1.25, rotation
within 10°.

Matches come from two detectors, SIFT and ORB, which pick up different structures. Their matches are
pooled into one fit; a match both detectors found at the same place counts once. The first version used
SIFT alone. ORB and pooling were added afterwards, with the acceptance rule unchanged, so all three
are reported:

| Matches used | Frames registered | Leg 2 (grassland) | Legs 4–5 (village, fields) | Vision − GPS, median (90th pct) |
|---|---|---|---|---|
| SIFT | 149 (43%) | 6/61 | 49/89 | 5.1 m (11.0 m) |
| ORB | 190 (55%) | 18/61 | 45/89 | 5.6 m (9.9 m) |
| **SIFT + ORB pooled (main)** | **244 (70%)** | **22/61** | **76/89** | **5.6 m (10.6 m)** |

The accepted fits are real matches, not chance alignments. Every accepted pooled fit lies within
12.3 m of GPS, while the 104 rejected fits land a median of 297 m away, which is where false matches
fall in the 700 m search window.

| On the 244 registered frames (pooled) | Result | Meaning |
|---|---|---|
| Vision − GPS position | median **5.6 m**, 90th pct 10.6 m | GPS and imagery agree to about the imagery's stated 5 m |
| Fixed map offset | (−3.1, +2.0) m; 95% CI east [−4.6, −1.5], north [0.7, 3.2] | a small shift of the imagery, within its stated 5 m |
| Heading error | median 1.6° | the logged yaw is right |
| Heading error vs yaw rate (up to 34°/s) | −0.02 s | video and SRT are in sync |
| Position offset vs velocity | −0.28 s [−0.33, −0.23] | the image is ~4 m behind GPS along the track |
| Scale vs measured footprint | 1.00 (p10–p90 0.96–1.07) | the measured footprint is right |

The SIFT-only and ORB-only fits give the same conclusions: time offsets of −0.30 s and −0.26 s, with
overlapping intervals.

**So GPS is good to ~5–10 m, and every retrieval error larger than that is a vision error.** The one small
systematic disagreement is a ~4 m along-track shift. The heading shows no lag, so it is not a video/SRT
misalignment. It is either latency in the logged position or a camera pitched ~1.2° off nadir; at
constant speed the two look the same. The one large telemetry problem was the footprint scale
(section 1).

### Seven cases, chosen by rule

`failure_cases.py` picks one query for each rule, skipping any query within 10 s of an earlier pick:
1. the largest error on a leg;
2. the middle of the longest run of errors over 200 m;
3. the worst query of the tile most often wrongly ranked first;
4. the same for the second such tile;
5. the most confident wrong answer;
6. the largest error in a turn;
7. a typical near miss.

Each image shows four panels:
- the frame;
- the model input;
- the top-1 tile;
- the satellite around GPS, with the measured footprint and the tile at GPS dashed.

| # | Query; error VLAD / GeM | What is going on | How to overcome it |
|---|---|---|---|
| 1 | 84, leg 2, village; **1,220 m** / 181 m | Houses, gardens and roads match a peri-urban tile 1.2 km away with the same mix. The descriptor encodes the type of place, not its layout. The score gap is low (unsure). | Isolated: neighbouring queries are 103–202 m off, so a motion prior removes it. Geometric re-ranking: the frame registers at GPS (within 9 m and 1°, 25 inliers). |
| 2 | 122, leg 2, grassland; 230 / 347 m | Uniform dry grass and scrub, green in August. Nothing distinctive; neither SIFT nor ORB registers it. | Not fixable per frame. Carry the position through with the drone's motion, and abstain when the gap is low. |
| 3 | 282, turn, fields; 164 / 69 m | A tile that is wrongly first for 13 queries. A straight hedgerow: the top-1 tile is the same hedgerow 164 m further along. The field turned from brown to green, and the turn blurs the frame. | Larger tiles that include the field corners; a sequence filter. |
| 4 | 136, leg 2; 122 / 123 m | The most distinctive object, a field, was bare in August and is green in October. The match fell back on grass strips that repeat 120 m away. A confident mistake (gap 0.020). | Season-robust features: cross-year Wayback pairs, or a second-date database. |
| 5 | 38, leg 1, meadow; 101 / 72 m | The same meadow 100 m away, and tiles 100 m apart share most of their ground. The most confident wrong answer (0.029). | The score gap cannot catch it. Needs sequence consistency or finer re-ranking. |
| 6 | 66, turn, village; 340 / 95 m | Another part of the village with similar houses and green plots. The telemetry is fine: the frame registers at GPS within (−2, +4) m and 1.2° during the turn. | Geometric re-ranking; a motion prior. |
| 7 | 219, connector, village; 65 / 34 m | The typical failure: the right place, one grid step off. Score gap 0.0006. | Re-rank the top 5 geometrically (the frame registers at GPS within 7 m), or compare only the tile region under the frame. |

![Case 1](outputs/results/failure_cases/case1_q084.jpg)
![Case 2](outputs/results/failure_cases/case2_q122.jpg)
![Case 3](outputs/results/failure_cases/case3_q282.jpg)
![Case 4](outputs/results/failure_cases/case4_q136.jpg)
![Case 5](outputs/results/failure_cases/case5_q038.jpg)
![Case 6](outputs/results/failure_cases/case6_q066.jpg)
![Case 7](outputs/results/failure_cases/case7_q219.jpg)

| Cause (largest effect first) | Evidence | Remedy |
|---|---|---|
| Neighbouring tiles look alike | 115 queries 50–100 m off; correct tile ranked 2–5 for 118 | Geometric re-ranking; tiles matched to the frame footprint |
| Season gap (August vs October) | Cases 1, 3, 4, 6 | Cross-year training pairs or database |
| Featureless ground | Legs 1–2 at 0.35; cases 2, 5; only 22 of 61 leg-2 frames register | Sequence or odometry; abstain on a low gap |
| Repeated structure | Cases 1, 3, 6; tiles wrongly first for 7–13 queries | Geometric verification; motion prior |
| Footprint scale | Up to 1.24×; the fix gave +0.02 R@1 | Measured and corrected |
| GPS / time sync | ~5 m; 4 m along-track shift | Not a factor at this scale |

## 6. One day to train or fine-tune

1. **Cheap fixes first (1–2 h).**
   - Use 400 m tiles to fit the measured footprint.
   - Re-rank the top 10 with geometric verification (the pooled SIFT + ORB matcher of section 5), which
     turns near misses into metre-level fixes.
   - Add a sequence filter: an HMM over tiles, moved between frames by odometry rather than GPS. It
     removes isolated jumps (case 1) and carries the position across featureless ground (case 2).
     - **Odometry source:** the frame-to-frame shift and rotation, which `measure_scale.py` already
       computes.
     - **Scale:** height above ground, from barometric altitude plus a terrain elevation model.
     - **If raw IMU and camera calibration were available:** visual-inertial odometry (e.g. OpenVINS)
       makes scale observable without the terrain model, though only weakly on constant-speed legs.
2. **Training pairs without new labels.**
   - Pairs: (north-up frame, satellite crop at GPS). Keep a pair only if geometric verification agrees
     with GPS within ~10 m, so GPS errors are not learned.
   - Add cross-year crops of the same place from the four Wayback captures. They are free positives for
     the season gap.
3. **Model.** Keep DINOv2 frozen. Train a small head on the layer-31 patches (a projection plus a
   learnable VLAD/SALAD aggregator). Use a contrastive loss with positives within 25 m and hard
   negatives from the tiles most often wrongly ranked first and from the distractor ring. Add colour and
   season, ±15% scale and ±5° rotation augmentation.
4. **Split by location, with a gap measured on the ground.**
   - Frames are ~350 m wide across the track. Adjacent legs are 100–150 m apart, and legs 2 and 4 come
     within 295 m of each other, so they share ground.
   - Clean split: **train on legs 1–2, test on leg 5** (≥ 431 m from any training frame), with legs 3–4
     as a buffer. Keep the test leg's satellite tiles out of training.
   - A random frame split would leak: consecutive frames overlap ~92%.
5. **Report** on the held-out leg with block-bootstrap intervals. Add a precision–coverage curve using
   the score gap.

**Training-free alternative: compare against SegVLAD.** SegVLAD ([Garg et al., ECCV
2024](https://arxiv.org/abs/2409.18049)) uses the same DINOv2 layer-31 features as AnyLoc. Instead of one
VLAD per image, it computes one per SAM segment plus its neighbours ("SuperSegments") and retrieves
segments. It targets partial overlap, which causes the near misses here: a frame covers only ~60% of a
tile.

- **Change only the pooling.** Keep the backbone, vocabulary, tiles, queries and 50 m metric. Write the
  segment pooling on these features rather than running the authors' repo.
- **Report:**
  - the paired R@1 difference, bootstrapped over the same blocks;
  - recall per leg;
  - the 7 failure cases scored again;
  - time per query.
- **Expected effect:**
  - Gains on near misses and in villages, where distinctive buildings and junctions can win.
  - No gain on grassland, where SAM finds few useful segments.
  - The season gap may hurt: a field that changed colour gets different segment boundaries.
- **Cost:**
  - SAM on 4,352 tiles takes hours on this GPU. Segmenting the mosaic once and clipping the segments to
    tiles is ~100× cheaper, but departs from the paper.
  - Segment descriptors need PCA (~1k dimensions) to fit in memory.
  - A cheaper first look: re-rank only AnyLoc's top 10 on leg 5.

## Limitations

- **Tile size and the measured frame.** The tile size came from the assumed footprint, so the corners of
  the larger measured frame fall outside the tile.
- **Measured footprint.** It is noisier in turns, and it cannot separate field of view from height
  above ground; a DEM would.
- **GPS checked on registered frames only.** GPS agreement is measured only on the 70% of frames that
  register. On most grassland frames nothing can confirm GPS.
- **One site, one day.** The results say little about other seasons or terrain.
