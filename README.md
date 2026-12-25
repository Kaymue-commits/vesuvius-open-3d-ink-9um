# Open 3D Ink Labels (~8–9 µm) & Cross-Scroll Benchmark

An open, multi-scroll **~8–9 µm isotropic 3D ink label dataset**, reproducible **harvesting pipeline**, side-by-side **visual comparisons**, and standardized **held-out benchmark** for the [Vesuvius Challenge 3D Ink Detection Prize](https://scrollprize.org/).

## Highlights (Aligned with Progress Prize Criteria)
- **Exhaustive Multi-Scroll ~8–9 µm 3D Dataset (v0.2)**: **5,646** labeled 128³ cubes (**1,788,056** organizer-supervised surface points, **453,503** ink points) across **all 5 eligible non-holdout scrolls** (**17 organizer-labeled segments**: `PHerc0139`, `PHerc0814`, `PHerc0500P2`, `PHerc0009B`, and `PHerc1667` / Scroll 4), with **10 verified sample 128³ `.npz` cubes** (2 per scroll) committed directly in `data/samples/`.
- **Exhaustive 52-Sample S3 Audit**: Audited all 52 samples in the official `vesuvius-challenge-open-data` catalog (`metadata/history/20261215T133518Z/metadata.json`). Only 7 samples have organizer `20260918` ink labels: 2 are excluded (`PHercParis4` out of scope; `PHerc0841` held out strictly for evaluation), leaving exactly **5 eligible non-holdout scrolls (17 segments)** — all 5 are included in v0.2 (up from 4 scrolls / 6 segments / 1,059 cubes in Pilot v0.1).
- **Exact half-cell `canvasmap` projection**: Maps organizer `20260918` ~2.2–2.4 µm labels onto native ~7.91–9.36 µm 3D CT grids using the C. Thomas & S. Chicoineau / `ScrollPrize/villa` PR #2877 half-cell grid resample — avoiding the ~7.5–8 px misalignment of naive index scaling.
- **Hardcoded holdout & scope guard**: `scripts/harvest_9um_3d_labels.py` enforces a compliance assertion refusing all 13 Grand Prize / 3D Ink holdout scrolls (`PHerc0125`, `0191`, `0211`, `0257`, `0268`, `0358`, `0800`, `0813`, `0826`, `1203`, `1218`, `1447`, `1545`), excludes `PHercParis4`, and keeps `PHerc0841` strictly held out for evaluation.
- **Standardized 3D ink benchmark (`scripts/eval_ink3d.py`)**: Implements exact Mann-Whitney **point AUC**, normal **band-max AUC (`k=1..4`)**, **Dice@0.5 / best-threshold Dice**, and a **longest-stroke / character-run readability proxy**, verified by built-in synthetic unit tests (`--self-test`).
- **Automated verification**: `scripts/verify_repo.py` runs all unit tests, checks SHA-256 integrity of every sample cube, audits zero holdout-scroll leakage, checks comparison figures, and verifies documentation numbers against JSON outputs.

## v0.4.0 — Pure-CT Automatic Umbilicus v2 + 13-Scroll Zero-Mesh 3D Ink Benchmark & Radial Unwrapper

This module adds the pure-CT automatic umbilicus v2, the completed 13/13 reserved-third core-ROI 3D ink benchmark, and the zero-mesh radial-shell unwrapper. It adds no label data.

### Pure-CT Automatic Umbilicus: v1 vs v2 (7 official-umbilicus holdout scrolls)

`pure_ct_umbilicus_v2/auto_umbilicus_v2.py` estimates the umbilicus from the level-5 CT pyramid only (no mesh, no segmentation, no external annotation). It builds a coherence-weighted 2D nematic structure-tensor field, scores candidate centres by FFT radial-alignment correlation with an inner-weighted nematic kernel plus a gentle distance-transform interior prior, then links centres along z with a 3D Viterbi dynamic program and robust z smoothing. All parameters are frozen (see `frozen_v2_params` in `pure_ct_umbilicus_v2/benchmarks/benchmark_v1_vs_v2_7scrolls.json`).

Metric: reserved-third normal-sign agreement (%) between the CT gradient's radial polarity measured from the official umbilicus and from the automatic umbilicus, plus the reserved-third median XY distance to the official umbilicus. Source: `pure_ct_umbilicus_v2/benchmarks/benchmark_v1_vs_v2_7scrolls.json`.

| Scroll | v1 sign agreement (%) | v2 sign agreement (%) | Δ sign (pp) | v1 reserved median XY error (vox / mm) | v2 reserved median XY error (vox / mm) | v1 runtime (s) | v2 runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PHerc0125 | 97.02 | 96.98 | -0.04 | 326.4 / 3.056 | 210.5 / 1.971 | 1.95 | 4.45 |
| PHerc0211 | 90.88 | 91.19 | +0.31 | 711.5 / 6.661 | 770.3 / 7.212 | 1.89 | 3.73 |
| PHerc0358 | 86.03 | 89.02 | +2.99 | 971.5 / 9.095 | 1152.9 / 10.794 | 0.98 | 2.43 |
| PHerc0800 | 90.0 | 88.99 | -1.01 | 976.8 / 8.44 | 1031.6 / 8.913 | 2.71 | 6.06 |
| PHerc0813 | 93.93 | 97.21 | +3.28 | 538.8 / 5.044 | 193.7 / 1.813 | 1.16 | 2.6 |
| PHerc0826 | 96.25 | 95.3 | -0.95 | 193.7 / 1.814 | 419.5 / 3.927 | 1.34 | 3.66 |
| PHerc1203 | 90.17 | 93.78 | +3.61 | 649.1 / 6.077 | 229.9 / 2.152 | 1.03 | 2.48 |
| **Mean / Min** | **92.04 / 86.03** | **93.21 / 88.99** | **+1.17 / +2.96** | **624.0 / 5.741** (mean of per-scroll medians) | **572.6 / 5.255** (mean of per-scroll medians) | **1.58** | **3.63** |

Summary: v2 raises mean sign agreement from **92.04%** to **93.21%** and the worst scroll from **86.03%** to **88.99%**. v2 is not uniformly better: PHerc0125 (-0.04 pp), PHerc0800 (-1.01 pp) and PHerc0826 (-0.95 pp) score lower on sign agreement than v1, and the reserved-third median XY error is larger for v2 on PHerc0211, PHerc0358, PHerc0800 and PHerc0826. Mean CPU runtime is 1.58 s/scroll for v1 and 3.63 s/scroll for v2.

![v1 vs v2 pure-CT umbilicus on 7 official holdout scrolls](pure_ct_umbilicus_v2/assets/qc_v1_vs_v2_7scrolls.png)

v2 umbilicus computed for the 6 evaluation scrolls without an official umbilicus (`pure_ct_umbilicus_v2/umbilicus_v2_auto/`, manifest `pure_ct_umbilicus_v2/umbilicus_v2_auto/manifest_6missing.json`):

| Scroll | v2 control points | v2 runtime (s, CPU) |
| --- | ---: | ---: |
| PHerc0191 | 297 | 3.61 |
| PHerc0257 | 295 | 3.65 |
| PHerc0268 | 232 | 5.96 |
| PHerc1218 | 364 | 3.99 |
| PHerc1447 | 380 | 4.97 |
| PHerc1545 | 328 | 3.14 |

![v2 pure-CT umbilicus on the 6 scrolls without an official umbilicus](pure_ct_umbilicus_v2/assets/qc_v2_6missing.png)

### 13/13 Grand Prize Evaluation Scrolls — Reserved-Third Core-ROI 3D Ink Benchmark

Each row is one reserved-third core ROI prediction (`ink3d_uint8.zarr`, uint8 ink probability) produced by `infer_dense_3d_ink.py` with frozen `reader-v3` + `reader-v4`. Ranking is by p99.9 descending, then max uint8 descending. Source: `pure_ct_umbilicus_v2/benchmarks/summary_13_scrolls_roi.json`; radial-shell columns from `pure_ct_umbilicus_v2/benchmarks/unwrap_summary.json`. The 6 scrolls without an official umbilicus used the pure-CT **v1** auto umbilicus cache for these runs.

| Rank (p99.9, max) | Scroll | ROI shape (Z×Y×X) | Voxel (µm) | Umbilicus used | Crops | max uint8 | p99.5 | p99.9 | p99.99 | mean uint8 | nonzero voxels | nonzero fraction | Best radial shell r [start, end) vox | Best shell score | Rank by shell score |
| ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 1 | PHerc0800 | 256×384×384 | 8.64 | official | 4 | 104 | 62.0 | 80.0 | 94.0 | 4.631098773744371 | 27,708,479 | 0.7340240213606093 | [136, 144) | 256.37557490664585 | 2 |
| 2 | PHerc0125 | 256×512×512 | 9.362 | official | 9 | 104 | 66.0 | 79.0 | 93.0 | 5.50169563293457 | 50,778,208 | 0.7566542625427246 | [184, 192) | 257.13050896360073 | 1 |
| 3 | PHerc0813 | 256×512×512 | 9.362 | official | 9 | 116 | 40.0 | 67.0 | 104.0 | 3.0350524187088013 | 46,685,719 | 0.6956714242696762 | [196, 204) | 153.5945202812036 | 3 |
| 4 | PHerc0268 | 256×512×512 | 8.64 | pure-CT auto v1 cache | 9 | 76 | 48.0 | 60.0 | 68.0 | 3.201681539416313 | 47,625,005 | 0.7096678763628006 | [264, 272) | 136.05149626731873 | 4 |
| 5 | PHerc1218 | 256×512×512 | 8.64 | pure-CT auto v1 cache | 9 | 85 | 31.0 | 58.0 | 76.0 | 1.822974070906639 | 42,657,095 | 0.6356402486562729 | [236, 244) | 121.81729437431068 | 5 |
| 6 | PHerc0826 | 256×512×512 | 9.362 | official | 9 | 79 | 35.0 | 56.0 | 69.0 | 1.881679579615593 | 43,329,228 | 0.6456558108329773 | [232, 240) | 69.10421043469796 | 9 |
| 7 | PHerc0257 | 256×512×512 | 9.362 | pure-CT auto v1 cache | 9 | 112 | 27.0 | 46.0 | 88.0 | 2.3417294174432755 | 53,228,608 | 0.7931680679321289 | [240, 248) | 96.03538711017109 | 7 |
| 8 | PHerc0358 | 256×512×512 | 9.362 | official | 9 | 61 | 33.0 | 45.0 | 54.0 | 4.562594369053841 | 55,788,014 | 0.8313061892986298 | [228, 236) | 114.00957310162084 | 6 |
| 9 | PHerc0191 | 256×512×512 | 9.362 | pure-CT auto v1 cache | 9 | 69 | 23.0 | 42.0 | 57.0 | 1.5578797161579132 | 45,151,970 | 0.6728167831897736 | [20, 28) | 73.22772673895679 | 8 |
| 10 | PHerc1203 | 256×512×512 | 9.362 | official | 9 | 55 | 18.0 | 30.0 | 45.0 | 1.5076813995838165 | 38,615,612 | 0.5754174590110779 | [120, 128) | 49.51029421557678 | 10 |
| 11 | PHerc0211 | 256×512×512 | 9.362 | official | 9 | 50 | 19.0 | 27.0 | 39.0 | 2.7268914878368378 | 56,562,804 | 0.842851459980011 | [132, 140) | 30.915078709682803 | 11 |
| 12 | PHerc1447 | 256×512×512 | 8.64 | pure-CT auto v1 cache | 9 | 47 | 14.0 | 22.0 | 36.0 | 2.4069302082061768 | 54,516,715 | 0.8123623579740524 | [108, 116) | 18.740114063041347 | 12 |
| 13 | PHerc1545 | 256×384×384 | 9.362 | pure-CT auto v1 cache | 4 | 30 | 15.0 | 22.0 | 26.0 | 1.395372019873725 | 26,134,195 | 0.692319737540351 | [136, 144) | 11.050298676309467 | 13 |

All 13 evaluation scrolls have a completed reserved-third ROI prediction (13/13 `done_line_present = true`).

**Honest diagnostic on radial-shell unwrapping.** `pure_ct_umbilicus_v2/unwrap_radial_shells.py` resamples each ROI into `(z, theta, r)` around the umbilicus and takes the maximum over r inside thin shells of constant radius (thickness 8, stride 4 voxels). A surface of constant radius `r = const` is a circular cylinder centred on the umbilicus; on eccentrically wound scrolls the real papyrus wraps are not circular about that axis, so a constant-r shell cuts obliquely across neighbouring wraps and mixes ink from different sheets. The master figure below shows elongated streaks and bands rather than readable letter forms, and **no readable Greek letters have been verified in these radial-shell strips**. Local single-sheet tracking and larger `1024x1024x512` slabs are in progress to address this.

![Master: best radial-shell strip of the top 8 scrolls by shell score](pure_ct_umbilicus_v2/assets/master_top8_unwrapped.png)

### One-Command Reproducibility (v0.4.0)

Pure-CT automatic umbilicus v2 (CPU):
```bash
python pure_ct_umbilicus_v2/auto_umbilicus_v2.py \
  --volume "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr" \
  --out ./pure_ct_umbilicus_v2/umbilicus_v2_auto/PHerc1545_recomputed.json
```

Reserved-third core-ROI 3D ink inference (run from the companion repository [vesuvius-3d-ink-detection](https://github.com/Kaymue-commits/vesuvius-3d-ink-detection), which contains `infer_dense_3d_ink.py`; the cached v2 umbilicus can be taken from this repository):
```bash
python infer_dense_3d_ink.py \
  --volume "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr" \
  --umbilicus auto \
  --umbilicus-cache /path/to/vesuvius-open-3d-ink-9um/pure_ct_umbilicus_v2/umbilicus_v2_auto/PHerc1545.json \
  --out-dir ./runs/PHerc1545_roi384 \
  --v3-ckpt /path/to/reader-v3.pth \
  --v4-ckpt /path/to/reader-v4.pth \
  --reserved-third --z-slices 256 --roi-around-umbilicus 384
```

Zero-mesh radial-shell unwrap of one prediction volume (CPU):
```bash
python pure_ct_umbilicus_v2/unwrap_radial_shells.py \
  --ink-zarr ./runs/PHerc1545_roi384/shard_0_of_1/ink3d_uint8.zarr \
  --umbilicus ./pure_ct_umbilicus_v2/umbilicus_v2_auto/PHerc1545.json \
  --scroll PHerc1545 \
  --out ./unwrapped
```

Batch mode over a runs directory (`<scroll>_roi*/shard_*/ink3d_uint8.zarr`), using official umbilicus JSONs when present and pure-CT auto JSONs otherwise:
```bash
python pure_ct_umbilicus_v2/unwrap_radial_shells.py --runs-dir ./runs --umbilicus-dir ./umbilicus --auto-umbilicus-dir ./umbilicus_auto --out ./unwrapped_13scrolls
```

### v0.4.0 Files

- `pure_ct_umbilicus_v2/auto_umbilicus_v2.py` — pure-CT umbilicus v2 (nematic structure-tensor radial-alignment FFT correlation + 3D Viterbi DP).
- `pure_ct_umbilicus_v2/unwrap_radial_shells.py` — zero-mesh cylindrical radial-shell unwrapper (CPU), single-volume and batch CLI.
- `pure_ct_umbilicus_v2/benchmarks/benchmark_v1_vs_v2_7scrolls.json`, `pure_ct_umbilicus_v2/benchmarks/summary_13_scrolls_roi.json`, `pure_ct_umbilicus_v2/benchmarks/unwrap_summary.json` — verified metric sources for the tables above.
- `pure_ct_umbilicus_v2/umbilicus_v2_auto/` — v2 umbilicus JSONs for `PHerc0191`, `PHerc0257`, `PHerc0268`, `PHerc1218`, `PHerc1447`, `PHerc1545`.
- `assets/qc_v1_vs_v2_7scrolls.png`, `assets/qc_v2_6missing.png`, `assets/master_top8_unwrapped.png`.

## v0.3 — Phase 2 Frozen 3D Ink Breakthrough on Held-Out PHerc0841

Date: 2026-12-25 (UTC+8, Asia/Shanghai). Full table, timings, and visual notes: [`RESULTS_v0.3.md`](RESULTS_v0.3.md). Raw metrics: [`results/phase2/summary_phase2_final.json`](results/phase2/summary_phase2_final.json). History: [`CHANGELOG.md`](CHANGELOG.md).

**Compliance**: 100% frozen official checkpoints (`reader-v3`, `reader-v4`), zero fine-tuned `ft0800` checkpoints, zero external mesh/segmentation.

| Config | Mean Pt AUC | Seg 1 (`w00`) | Seg 2 | Seg 3 (Curved) | Band-Max AUC | Best Dice | `±3` Slab Mass (Ink) | `±8..12` Nbr Leak (Ink) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp_c_rev` (8× TTA baseline, 8085.1s) | `0.78497` | `0.81820` | `0.85686` | `0.67986` | `0.79227` | `0.6147` | N/A | N/A |
| `phase1_v3_1x` (1× TTA, 653.6s) | `0.78987` | `0.82924` | `0.84885` | `0.69152` | `0.78818` | `0.6126` | `31.79%` | `35.18%` |
| `phase2_v3_rot4` (GPU 0, 4× TTA) | `0.80415` | **`0.84012`** | `0.86038` | `0.71196` | `0.80299` | `0.6192` | `31.85%` | `35.13%` |
| `phase2_v4_rot4` (GPU 1, 4× TTA) | `0.79821` | `0.80461` | `0.85426` | **`0.73576`** | `0.79367` | `0.6221` | `31.47%` | `35.66%` |
| `ens_v3_50_v4_50` (50/50 raw) | **`0.80668`** | `0.83148` | **`0.86413`** | `0.72443` | `0.80550` | `0.6265` | `31.67%` | `35.39%` |
| **`ens50_relu025_p15`** (`ReLU(p-0.25)^1.5`) | **`0.80668`** | `0.83149` | **`0.86413`** | `0.72443` | `0.80550` | **`0.6273`** | **`39.84%`** | **`25.72%`** |
| **`ens65_relu025_p15`** (`ReLU(p-0.25)^1.5`) | `0.80656` | `0.83521` | `0.86379` | `0.72067` | **`0.80569`** | `0.6246` | `39.81%` | `25.74%` |

- `ens_v3_50_v4_50` reached **`0.80668`** mean Point AUC (**`+0.02171`** over `Exp-C rev` `0.78497`, **`+0.01681`** over Phase 1 `0.78987`), while running in **37.5 min** wall-clock (2.15× faster than `Exp-C rev`'s 2.25 h).
- 100% zero-mesh monotone background-subtracted sharpening **`ReLU(p - 0.25)^1.5`** preserves **100% of within-sheet ranking** (`0.80668` / `0.80656` Point AUC, `0.00000` loss) while raising `±3` slab mass from **`31.67% -> 39.84%` (`+8.17 pts`)**, slashing `±8..12` neighbor leakage from **`35.39% -> 25.72%` (`-9.67 pts`)**.

Verified timings: `phase2_v3_rot4` on GPU 0, `2240.4 s` (37.3 min), `~7.52 s/win`, 298 active windows; `phase2_v4_rot4` on GPU 1, `2252.8 s` (37.5 min), `~7.56 s/win`, 298 active windows.

### Honest Visual Assessment

- **Seg 1 (`20260220213127`, `Μ / ΠΕ / ΕΠ`)**: Diagonal smearing artifacts seen in `Exp-C rev` (especially in lower-left `ΕΠ`) are eliminated, and `Phase2+ReLU(p-0.25)^1.5` gives noticeably darker, cleaner empty papyrus and tighter `ΠΕ`/`ΕΠ` stroke clusters. However, strokes remain soft/blobby rather than crisp standalone letters (e.g., top bar of `Π` and outer curve of `Ε` are still faint).
- **Seg 2 (`20260220214732`, `ΑΝ / CK`)**: Clearest visual win — `Α`, `Ν`, `C`, `K` have noticeably cleaner figure-ground separation and smoother strokes than `Exp-C rev` (which had harsh dark vertical cut artifacts through `Ν`).
- **Seg 3 (`20260221022814`, `Κ`)**: Upper-half false-positive streaks from `Exp-C rev` are substantially suppressed and the main `Κ` junction + lower-right stroke are better localized, though `Κ` still appears as a soft bright cluster rather than a sharp standalone glyph without GT reference.

In short: strokes are cleaner, and the diagonal smearing and vertical cut seams are removed, especially `ΑΝ / CK` on Seg 2, while the strokes are still soft rather than razor-sharp calligraphy.

The fourth panel of each PNG is labeled `Phase2 Ens 65/35 (4x)`; the fifth is `Phase2+ReLU(p-0.25)^1.5` applied to that 65/35 ensemble (`ens65_relu025_p15`, mean Point AUC `0.80656`). The headline `0.80668` is the 50/50 ensemble.

![Phase 2 comparison, Seg 1](figures/phase2_compare_20260220213127.png)

![Phase 2 comparison, Seg 2](figures/phase2_compare_20260220214732.png)

![Phase 2 comparison, Seg 3](figures/phase2_compare_20260221022814.png)

### Crop size

`scripts/ink3d/run_step3_curved.py` defaults to `--side 256`. This README already states held-out PHerc0841 is 9.366 µm. 256 × 9.366 µm = 2.397696 mm, which is ≤ 2.5 mm. That product is arithmetic from those two documented values, not a separately timed measurement in the Phase 2 report.

### Reproduce v0.3

Scripts live in `scripts/ink3d/`. Defaults are relative to the working directory; override any path on the command line. Inference needs PyTorch, zarr, NumPy, and the `koine_machines` reader loader used by the official frozen checkpoints. Evaluation needs NumPy, SciPy, and Pillow.

```bash
# Phase 2: frozen reader-v3, curved sheet, polarity -1, rot4 TTA
python scripts/ink3d/run_step3_curved.py \
  --checkpoint models/reader-v3/reader-v3.pth \
  --umbilicus umbilicus_0841/umbilicus_grad_ray.json \
  --polarity -1 --stride-w 2 --tta-mode rot4 --batch-size 32 \
  --points-npz bench_0841/points_0841_9um.npz \
  --vol9 bench_0841/vol9.zarr/0 \
  --out-dir phase2/v3_rot4

# Phase 2: frozen reader-v4, same geometry
python scripts/ink3d/run_step3_curved.py \
  --checkpoint models/reader-v4/reader-v4.pth \
  --umbilicus umbilicus_0841/umbilicus_grad_ray.json \
  --polarity -1 --stride-w 2 --tta-mode rot4 --batch-size 32 \
  --points-npz bench_0841/points_0841_9um.npz \
  --vol9 bench_0841/vol9.zarr/0 \
  --out-dir phase2/v4_rot4

# Phase 1 reference used by the evaluator: reader-v3 curved+gauss, 1x TTA (writes step3_curved/step3_curved_gauss_wide25.npz)
python scripts/ink3d/run_step3_curved.py --polarity -1 --tta-mode none --stride-w 2 --batch-size 32 --out-dir step3_curved

# Phase 1 radial sweep: evaluates both umbilicus polarities s=+1 and s=-1 in one pass
python scripts/ink3d/run_step2_radial.py --tta-mode none --stride-w 2 --batch-size 32 --out-dir step2_radial

# Final Phase 2 evaluation, ensembles, ReLU(p-0.25)^1.5, and comparison PNGs
# Expects step3_curved/step3_curved_gauss_wide25.npz, phase2/v3_rot4/, phase2/v4_rot4/,
# phase2/sheetness_ct_wide25.npz, the points npz, and the Exp-C rev prediction npz.
python scripts/ink3d/phase2/eval_phase2_final.py \
  --base . \
  --points-npz bench_0841/points_0841_9um.npz \
  --exp-c-rev runs/exp_c/exp_c_reader_v3_rev_preds.npz \
  --out-dir phase2/eval_final
```

`eval_phase2_final.py` imports `eval_phase2.py` from the same directory. The committed `results/phase2/summary_phase2_final.json` is the verified output of that evaluation.

## v0.2 Dataset Summary (`data/scroll_inventory.json`)

| Scroll | Voxel Size | Segments | Supervised Points | Ink Points | Ink Frac | 128³ Cubes | Samples in Repo |
|---|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0139` | 9.362 µm | 8 | 293,607 | 98,254 | 0.3346 | 907 | 2 |
| `PHerc0814` | 9.362 µm | 1 | 23,485 | 7,381 | 0.3143 | 67 | 2 |
| `PHerc0500P2` | 9.362 µm | 1 | 113,233 | 24,087 | 0.2127 | 241 | 2 |
| `PHerc0009B` | 8.640 µm | 1 | 110,730 | 24,773 | 0.2237 | 281 | 2 |
| `PHerc1667` (Scroll 4) | 7.910 µm | 6 | 1,247,001 | 299,008 | 0.2398 | 4,150 | 2 |
| **Total (5 scrolls)** | **7.91–9.36 µm** | **17** | **1,788,056** | **453,503** | **0.2536** | **5,646** | **10** |

See [`DATASET_CARD.md`](DATASET_CARD.md) for cube format, volume URLs, S3 audit details, and coordinate conventions.

## Visual Comparisons (Real Data)

### 1. Native ~8–9 µm CT vs Organizer 3D Ink Labels Across All 5 Scrolls
Each row shows a real 128³ sample cube from `data/samples/`: native CT cross-section, voxel-aligned supervised papyrus surface (cyan) + organizer `20260918` ink (orange), and 3D-to-2D sheet projection.

![All 5 Eligible Non-Holdout Scrolls: CT vs Organizer 3D Ink Labels](figures/dataset_5scrolls_ct_vs_labels.png)

### 2. Held-Out PHerc0841 (9.366 µm): Organizer GT vs Official 3D Models Side-by-Side
Real-data side-by-side comparison on all 3 held-out PHerc0841 benchmark segments (60,213 strict points): Organizer `20260918` ground truth vs official `scrollprize/stos`, single-scroll fine-tuned `stos_9um_exp2`, and official `scrollprize/ink_3d_dino_guided` (band-max ±4 voxels).

![Held-Out PHerc0841: Organizer GT vs Official 3D Models](figures/benchmark_0841_methods_comparison.png)

## Quantitative Baselines (`results/pherc0139_baselines.json` & [`BENCHMARK.md`](BENCHMARK.md))

### Same-Scroll PHerc0139 9.362 µm (1,124 train / 105 val chunks, 4,029,119 val voxels)
| Model | Pooled Val AUC | Chunk-Mean Val AUC | Finding |
|---|---:|---:|---|
| `scrollprize/stos` zero-shot | **0.4624** | 0.4644 | 2.4 µm checkpoint does not transfer zero-shot to 9.362 µm |
| `stos_9um_exp2` EMA (best step 6,000) | **0.6131** | 0.5705 | Student peak 0.6194; clear improvement from 9 µm fine-tuning |
| `stos_9um_exp2` EMA (step 40,000) | **0.5846** | 0.5359 | Single-scroll overfitting after step 6,000 → motivates multi-scroll data |

### Held-Out PHerc0841 9.366 µm (6 Default Tiles, 60,213 Strict Points)
- Upstream PR #2877 reference for `scrollprize/stos`: mean point AUC **0.550**, mean band-max AUC (±4 voxels) **0.546** (vs 2D Reader V3 reference **0.875**).
- Local `scripts/eval_ink3d.py` measurements on the same held-out points (mean over 3 segments):

| Model | Point AUC (Mean) | Band-Max AUC ±4 (Mean) | Results |
|---|---:|---:|---|
| `scrollprize/stos` (local `eval_ink3d.py` reproduction) | 0.5506 (0.55057) | 0.5458 (0.54576) | `results/g0_stos_official.json` |
| `stos_9um_exp2` (fine-tuned on PHerc0139 9.362 µm) | 0.5533 (0.55329) | 0.5567 (0.55674) | `results/g0_stos_exp2.json` |
| `scrollprize/ink_3d_dino_guided` (128³ EMA) | 0.5979 (0.59790) | 0.5955 (0.59545) | `results/g0_dino_official.json` |

- See [`BENCHMARK.md`](BENCHMARK.md) for the full per-segment protocol and how to submit your model's scores using `scripts/eval_ink3d.py`.

## Quick Start (10-Second Verification)
```bash
pip install numpy scipy tifffile pillow "zarr>=3"

# 1. Run full verification suite (unit tests, compliance guard, sample cube SHA-256, figures, doc sync)
python scripts/verify_repo.py

# 2. Load any included 128^3 sample cube
python -c "import numpy as np; d = np.load('data/samples/PHerc1667_c25_14_7.npz'); print({k: d[k].shape for k in d.files})"

# 3. Re-harvest full 5-scroll / 17-segment manifest & sample cubes from public Vesuvius Open Data
python scripts/harvest_9um_3d_labels.py --out-dir data --samples-per-scroll 2

# 4. Regenerate dataset comparison figure
python scripts/generate_figures.py --root .
```

## Licenses
- **Code (`scripts/`)**: MIT License ([`LICENSE`](LICENSE)).
- **Derived Dataset Manifests & Sample Cubes (`data/`)**: CC BY-NC 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md)), following upstream Vesuvius Challenge Open Data terms.
