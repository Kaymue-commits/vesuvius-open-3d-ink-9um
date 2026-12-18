# Dataset Card: Open 3D Ink Labels (~8–9 µm) v0.2

## Overview
`vesuvius-open-3d-ink-9um` is an open, multi-scroll, ~8–9 µm isotropic 3D ink label dataset and harvesting pipeline for the Vesuvius Challenge 3D Ink Detection task. It maps organizer `20260918` human ink labels (annotated on ~2.2–2.4 µm renders) directly into native ~7.91–9.36 µm 3D CT voxel coordinates using the exact half-cell `canvasmap` grid resample (C. Thomas & S. Chicoineau / `ScrollPrize/villa` PR #2877), eliminating the ~7.5–8 px misalignment caused by naive index scaling.

## Exhaustive Public Scroll Audit
We audited all **52 samples** in the official `vesuvius-challenge-open-data` S3 metadata snapshot (`metadata/history/20261215T133518Z/metadata.json`) plus `dl.ash2txt.org`:
- **7 samples** in the S3 bucket carry organizer `20260918` ink labels.
- **2** of those 7 are strictly excluded: `PHercParis4` (out of scope) and `PHerc0841` (reserved exclusively as the held-out cross-scroll benchmark).
- **13** Grand Prize / 3D Ink holdout scrolls (`PHerc0125`, `0191`, `0211`, `0257`, `0268`, `0358`, `0800`, `0813`, `0826`, `1203`, `1218`, `1447`, `1545`) are hardcoded as forbidden.
- **5 eligible non-holdout scrolls (17 segments)** remain — **all 5 scrolls and all 17 segments** are included in v0.2 (expanding Pilot v0.1 from 4 scrolls / 6 segments / 1,059 cubes to 5 scrolls / 17 segments / 5,646 cubes).

## v0.2 Inventory (Verified from `data/scroll_inventory.json`)

| Scroll | Voxel Size | Volume Zarr | Labeled Segments | Supervised Points | Ink Points | Ink Fraction | 128³ Cubes (≥25 pts) | Sample Cubes in Repo |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `PHerc0139` | 9.362 µm | `20250728140407-9.362um-1.2m-113keV-masked.zarr` | 8 (`w030`, `w040`, `w041`, `w043`, `w044`, `w045`, `w039`, `w035`) | 293,607 | 98,254 | 0.3346 | 907 | 2 |
| `PHerc0814` | 9.362 µm | `20250804134230-9.362um-1.2m-113keV-masked.zarr` | 1 (`46527_2um_try2`) | 23,485 | 7,381 | 0.3143 | 67 | 2 |
| `PHerc0500P2` | 9.362 µm | `20250820143440-9.362um-1.2m-113keV-masked.zarr` | 1 (`20250825181859--1`) | 113,233 | 24,087 | 0.2127 | 241 | 2 |
| `PHerc0009B` | 8.640 µm | `20250521125136-8.640um-1.2m-116keV-masked.zarr` | 1 (`auto_grown_..._inp_hr`) | 110,730 | 24,773 | 0.2237 | 281 | 2 |
| `PHerc1667` (Scroll 4) | 7.910 µm | `20231117161658.zarr` (`dl.ash2txt.org`, uint16 `>> 8` → uint8) | 6 (`w013`, `w018`, `w023`, `w028`, `w029`, `w031`) | 1,247,001 | 299,008 | 0.2398 | 4,150 | 2 |
| **Total (5 scrolls)** | **7.91–9.36 µm** | | **17 segments** | **1,788,056** | **453,503** | **0.2536** | **5,646** | **10** |

## Sample Cube Format (`data/samples/*.npz`)
Each compressed `.npz` file contains one native 128³ Zarr chunk aligned to the scroll's ~8–9 µm CT grid:
- `ct`: `uint8 (128, 128, 128)` — native ~7.91–9.36 µm CT subvolume in `(z, y, x)` order (for `PHerc1667` uint16 chunks, converted via `arr16 >> 8`).
- `sup`: `uint8 (128, 128, 128)` — binary mask of organizer-supervised papyrus surface voxels inside the cube.
- `ink`: `uint8 (128, 128, 128)` — binary mask of organizer-labeled ink voxels inside the cube (`ink <= sup`).
- `origin_zyx`: `int64 (3,)` — `(z0, y0, x0)` voxel origin in the scroll's level-0 volume.
- `voxel_um`: `float32` — isotropic voxel size in micrometres.

## Reproducing the Full 5,646-Cube Dataset
```bash
python scripts/harvest_9um_3d_labels.py --out-dir data --samples-per-scroll 2
```
All 5,646 cube coordinates, volume names, and point counts are listed in `data/manifest.csv`.
