# Open 3D Ink Labels (~8–9 µm) & Cross-Scroll Benchmark

An open, multi-scroll **~8–9 µm isotropic 3D ink label dataset**, reproducible **harvesting pipeline**, side-by-side **visual comparisons**, and standardized **held-out benchmark** for the [Vesuvius Challenge 3D Ink Detection Prize](https://scrollprize.org/).

## Highlights (Aligned with Progress Prize Criteria)
- **Exhaustive Multi-Scroll ~8–9 µm 3D Dataset (v0.2)**: **5,646** labeled 128³ cubes (**1,788,056** organizer-supervised surface points, **453,503** ink points) across **all 5 eligible non-holdout scrolls** (**17 organizer-labeled segments**: `PHerc0139`, `PHerc0814`, `PHerc0500P2`, `PHerc0009B`, and `PHerc1667` / Scroll 4), with **10 verified sample 128³ `.npz` cubes** (2 per scroll) committed directly in `data/samples/`.
- **Exhaustive 52-Sample S3 Audit**: Audited all 52 samples in the official `vesuvius-challenge-open-data` catalog (`metadata/history/20261215T133518Z/metadata.json`). Only 7 samples have organizer `20260918` ink labels: 2 are excluded (`PHercParis4` out of scope; `PHerc0841` held out strictly for evaluation), leaving exactly **5 eligible non-holdout scrolls (17 segments)** — all 5 are included in v0.2 (up from 4 scrolls / 6 segments / 1,059 cubes in Pilot v0.1).
- **Exact half-cell `canvasmap` projection**: Maps organizer `20260918` ~2.2–2.4 µm labels onto native ~7.91–9.36 µm 3D CT grids using the C. Thomas & S. Chicoineau / `ScrollPrize/villa` PR #2877 half-cell grid resample — avoiding the ~7.5–8 px misalignment of naive index scaling.
- **Hardcoded holdout & scope guard**: `scripts/harvest_9um_3d_labels.py` enforces a compliance assertion refusing all 13 Grand Prize / 3D Ink holdout scrolls (`PHerc0125`, `0191`, `0211`, `0257`, `0268`, `0358`, `0800`, `0813`, `0826`, `1203`, `1218`, `1447`, `1545`), excludes `PHercParis4`, and keeps `PHerc0841` strictly held out for evaluation.
- **Standardized 3D ink benchmark (`scripts/eval_ink3d.py`)**: Implements exact Mann-Whitney **point AUC**, normal **band-max AUC (`k=1..4`)**, **Dice@0.5 / best-threshold Dice**, and a **longest-stroke / character-run readability proxy**, verified by built-in synthetic unit tests (`--self-test`).
- **Automated verification**: `scripts/verify_repo.py` runs all unit tests, checks SHA-256 integrity of every sample cube, audits zero holdout-scroll leakage, checks comparison figures, and verifies documentation numbers against JSON outputs.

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
