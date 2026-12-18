# Open 3D Ink Labels (~9 µm) & Cross-Scroll Benchmark

An open, multi-scroll **~9 µm isotropic 3D ink label dataset**, reproducible **harvesting pipeline**, and standardized **held-out benchmark** for the [Vesuvius Challenge 3D Ink Detection Prize](https://scrollprize.org/).

## Highlights (Aligned with Progress Prize Criteria)
- **Multi-scroll ~9 µm 3D dataset (Pilot v0.1)**: **1,059** labeled 128³ cubes (**409,230** organizer-supervised surface points, **112,356** ink points) across **4 strictly non-holdout scrolls** (`PHerc0139`, `PHerc0814`, `PHerc0500P2`, `PHerc0009B`), with **8 verified sample 128³ `.npz` cubes** committed directly in `data/samples/` for immediate download and testing.
- **Exact half-cell `canvasmap` projection**: Maps organizer `20260918` 2.4 µm labels onto native ~9 µm 3D CT grids using the C. Thomas & S. Chicoineau / `ScrollPrize/villa` PR #2877 half-cell grid resample — avoiding the ~7.5–8 px misalignment of naive index scaling.
- **Hardcoded holdout & scope guard**: `scripts/harvest_9um_3d_labels.py` enforces a compliance assertion refusing all 13 Grand Prize / 3D Ink holdout scrolls (`PHerc0125`, `0191`, `0211`, `0257`, `0268`, `0358`, `0800`, `0813`, `0826`, `1203`, `1218`, `1447`, `1545`), excludes `PHercParis4`, and keeps `PHerc0841` strictly held out for evaluation.
- **Standardized 3D ink benchmark (`scripts/eval_ink3d.py`)**: Implements exact Mann-Whitney **point AUC**, normal **band-max AUC (`k=1..4`)**, **Dice@0.5 / best-threshold Dice**, and a **longest-stroke / character-run readability proxy**, verified by built-in synthetic unit tests (`--self-test`).
- **Automated verification**: `scripts/verify_repo.py` runs all unit tests, checks SHA-256 integrity of every sample cube, audits zero holdout-scroll leakage, and verifies documentation numbers against JSON outputs.

## Pilot v0.1 Dataset Summary (`data/scroll_inventory.json`)

| Scroll | Voxel Size | Segments | Supervised Points | Ink Points | Ink Frac | 128³ Cubes | Samples in Repo |
|---|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0139` | 9.362 µm | 3 | 161,782 | 56,115 | 0.3469 | 470 | 2 |
| `PHerc0814` | 9.362 µm | 1 | 23,485 | 7,381 | 0.3143 | 67 | 2 |
| `PHerc0500P2` | 9.362 µm | 1 | 113,233 | 24,087 | 0.2127 | 241 | 2 |
| `PHerc0009B` | 8.640 µm | 1 | 110,730 | 24,773 | 0.2237 | 281 | 2 |
| **Total** | **8.64–9.36 µm** | **6** | **409,230** | **112,356** | **0.2746** | **1,059** | **8** |

See [`DATASET_CARD.md`](DATASET_CARD.md) for cube format, S3 volume names, and coordinate conventions.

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
pip install numpy scipy tifffile "zarr>=3"

# 1. Run full verification suite (unit tests, compliance guard, sample cube SHA-256, doc sync)
python scripts/verify_repo.py

# 2. Load any included 128^3 9 um sample cube
python -c "import numpy as np; d = np.load('data/samples/PHerc0139_c26_22_17.npz'); print({k: d[k].shape for k in d.files})"

# 3. Re-harvest full manifest & sample cubes from public Vesuvius S3
python scripts/harvest_9um_3d_labels.py --out-dir data --samples-per-scroll 2
```

## Licenses
- **Code (`scripts/`)**: MIT License ([`LICENSE`](LICENSE)).
- **Derived Dataset Manifests & Sample Cubes (`data/`)**: CC BY-NC 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md)), following upstream Vesuvius Challenge Open Data terms.
