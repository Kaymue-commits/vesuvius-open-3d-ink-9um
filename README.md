# Open 3D Ink Labels (~8–9 µm) & Cross-Scroll Benchmark

An open, multi-scroll **~8–9 µm isotropic 3D ink label dataset**, reproducible **harvesting pipeline**, side-by-side **visual comparisons**, and standardized **held-out benchmark** for the [Vesuvius Challenge 3D Ink Detection Prize](https://scrollprize.org/).

## Highlights (Aligned with Progress Prize Criteria)
- **Exhaustive Multi-Scroll ~8–9 µm 3D Dataset (v0.2)**: **5,646** labeled 128³ cubes (**1,788,056** organizer-supervised surface points, **453,503** ink points) across **all 5 eligible non-holdout scrolls** (**17 organizer-labeled segments**: `PHerc0139`, `PHerc0814`, `PHerc0500P2`, `PHerc0009B`, and `PHerc1667` / Scroll 4), with **10 verified sample 128³ `.npz` cubes** (2 per scroll) committed directly in `data/samples/`.
- **Exhaustive 52-Sample S3 Audit**: Audited all 52 samples in the official `vesuvius-challenge-open-data` catalog (`metadata/history/20261215T133518Z/metadata.json`). Only 7 samples have organizer `20260918` ink labels: 2 are excluded (`PHercParis4` out of scope; `PHerc0841` held out strictly for evaluation), leaving exactly **5 eligible non-holdout scrolls (17 segments)** — all 5 are included in v0.2 (up from 4 scrolls / 6 segments / 1,059 cubes in Pilot v0.1).
- **Exact half-cell `canvasmap` projection**: Maps organizer `20260918` ~2.2–2.4 µm labels onto native ~7.91–9.36 µm 3D CT grids using the C. Thomas & S. Chicoineau / `ScrollPrize/villa` PR #2877 half-cell grid resample — avoiding the ~7.5–8 px misalignment of naive index scaling.
- **Hardcoded holdout & scope guard**: `scripts/harvest_9um_3d_labels.py` enforces a compliance assertion refusing all 13 Grand Prize / 3D Ink holdout scrolls (`PHerc0125`, `0191`, `0211`, `0257`, `0268`, `0358`, `0800`, `0813`, `0826`, `1203`, `1218`, `1447`, `1545`), excludes `PHercParis4`, and keeps `PHerc0841` strictly held out for evaluation.
- **Standardized 3D ink benchmark (`scripts/eval_ink3d.py`)**: Implements exact Mann-Whitney **point AUC**, normal **band-max AUC (`k=1..4`)**, **Dice@0.5 / best-threshold Dice**, and a **longest-stroke / character-run readability proxy**, verified by built-in synthetic unit tests (`--self-test`).
- **Automated verification**: `scripts/verify_repo.py` runs all unit tests, checks SHA-256 integrity of every sample cube, audits zero holdout-scroll leakage, checks comparison figures, and verifies documentation numbers against JSON outputs.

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
