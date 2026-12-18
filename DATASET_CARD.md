# Dataset Card: Open 3D Ink Labels (~9 µm) Pilot v0.1

## Overview
`vesuvius-open-3d-ink-9um` is an open, multi-scroll, ~9 µm isotropic 3D ink label dataset and harvesting pipeline for the Vesuvius Challenge 3D Ink Detection task. It maps organizer `20260918` human ink labels (annotated on ~2.4 µm renders) directly into native ~9 µm 3D CT voxel coordinates using the exact half-cell `canvasmap` grid resample (C. Thomas & S. Chicoineau / `ScrollPrize/villa` PR #2877), eliminating the ~7.5–8 px misalignment caused by naive index scaling.

## Pilot v0.1 Inventory (Verified from `data/scroll_inventory.json`)

| Scroll | Voxel Size | Volume Zarr | Labeled Segments | Supervised Points | Ink Points | Ink Fraction | 128³ Cubes (≥25 pts) | Sample Cubes in Repo |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `PHerc0139` | 9.362 µm | `20250728140407-9.362um-1.2m-113keV-masked.zarr` | 3 (`w040`, `w041`, `w044`) | 161,782 | 56,115 | 0.3469 | 470 | 2 |
| `PHerc0814` | 9.362 µm | `20250804134230-9.362um-1.2m-113keV-masked.zarr` | 1 (`46527_2um_try2`) | 23,485 | 7,381 | 0.3143 | 67 | 2 |
| `PHerc0500P2` | 9.362 µm | `20250820143440-9.362um-1.2m-113keV-masked.zarr` | 1 (`20250825181859--1`) | 113,233 | 24,087 | 0.2127 | 241 | 2 |
| `PHerc0009B` | 8.640 µm | `20250521125136-8.640um-1.2m-116keV-masked.zarr` | 1 (`auto_grown_..._inp_hr`) | 110,730 | 24,773 | 0.2237 | 281 | 2 |
| **Total (4 scrolls)** | **8.64–9.36 µm** | | **6 segments** | **409,230** | **112,356** | **0.2746** | **1,059** | **8** |

## Sample Cube Format (`data/samples/*.npz`)
Each compressed `.npz` file contains one native 128³ Zarr chunk aligned to the scroll's ~9 µm CT grid:
- `ct`: `uint8 (128, 128, 128)` — native ~9 µm CT subvolume in `(z, y, x)` order.
- `sup`: `uint8 (128, 128, 128)` — binary mask of organizer-supervised papyrus surface voxels inside the cube.
- `ink`: `uint8 (128, 128, 128)` — binary mask of organizer-labeled ink voxels inside the cube (`ink <= sup`).
- `origin_zyx`: `int64 (3,)` — `(z0, y0, x0)` voxel origin in the scroll's level-0 ~9 µm volume.
- `voxel_um`: `float32` — isotropic voxel size in micrometres.

## Reproducing the Full 1,059-Cube Dataset
```bash
python scripts/harvest_9um_3d_labels.py --out-dir data --samples-per-scroll 2
```
All 1,059 cube coordinates, S3 volume names, and point counts are listed in `data/manifest.csv`.
