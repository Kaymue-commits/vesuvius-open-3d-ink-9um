# Changelog

## v0.5.0 — 2026-12-26 (UTC+8, Asia/Shanghai)

3D-normal auto-orienting pure-CT single-sheet unwrapper + root-cause diagnostic.

- Added `pure_ct_umbilicus_v2/unwrap_local_sheet_3d.py`: estimates the 3D structure-tensor sheet normal at each ink peak and dispatches to Mode XY (`|nz| >= 0.6`, smooth `z*(y,x)` height field) or Mode ZS (`|nz| < 0.6`, tangent-tracked `(z, s)` sheet). Zero external mesh, CPU-only. All paths are CLI arguments; `--smoke-test` runs a synthetic CPU self-test of both modes.
- Added four visual proof figures under `pure_ct_umbilicus_v2/assets/`. The tracked single-sheet CT panels recover single-sheet fibre/sheet texture; the ink panels of the current umbilicus-core ROIs show diffuse blobs, and no readable Greek letters have been verified yet.
- Added `results/diag_root_cause_and_outer_rois.json`: CT intensity spread (PHerc0841 std 44.20 vs PHerc0800 28.01, PHerc0125 34.29, PHerc0268 29.42, PHerc0813 40.64) and full-scroll radius (r_p98 3868.8 / 3177.7 / 2950.3 vox); earlier umbilicus-core ROIs covered 13.2%–17.4% of r_p98.
- `scripts/verify_repo.py` now also runs the unwrapper smoke test, checks the four figures, and checks the diagnostic numbers quoted in README.md.

## v0.4.0 — 2026-12-26 (UTC+8, Asia/Shanghai)

Pure-CT automatic umbilicus v2 + 13-scroll zero-mesh 3D ink benchmark & radial unwrapper.

- Added `pure_ct_umbilicus_v2/` with `auto_umbilicus_v2.py`, `unwrap_radial_shells.py`, verified benchmark JSONs, QC figures, and v2 umbilicus JSONs for the 6 evaluation scrolls without an official umbilicus.
- 7-scroll holdout: mean reserved-third normal-sign agreement v1 92.04% -> v2 93.21%; minimum v1 86.03% -> v2 88.99%.
- 13/13 evaluation scrolls have a completed reserved-third core-ROI prediction. No readable Greek letters have been verified in the radial-shell strips.

## v0.3 — 2026-12-25 (UTC+8, Asia/Shanghai)

Phase 2 frozen `reader-v3` + `reader-v4` 3D ink breakthrough on held-out `PHerc0841` (all 3 segments).

- Best mean Point AUC **`0.80668`** (`ens_v3_50_v4_50` and `ens50_relu025_p15`), **`+0.02171`** over `Exp-C rev` `0.78497`, **`+0.01681`** over Phase 1 `0.78987`.
- Zero-mesh monotone sharpening `ReLU(p - 0.25)^1.5` keeps mean Point AUC at `0.80668` while raising `±3` slab mass from `31.67%` to `39.84%` and cutting `±8..12` neighbor leakage from `35.39%` to `25.72%`.
- Compliance recorded for the run: 100% frozen official checkpoints (`reader-v3`, `reader-v4`), zero fine-tuned `ft0800` checkpoints, zero external mesh/segmentation.
- Added reproducible Phase 1 / Phase 2 scripts under `scripts/ink3d/` (machine-local default paths replaced by relative defaults; every path remains overridable on the command line). `scripts/ink3d/phase2/eval_phase2.py` is included because `eval_phase2_final.py` imports it.
- Added `figures/phase2_compare_*.png`, `results/phase2/summary_phase2_final.json`, and [`RESULTS_v0.3.md`](RESULTS_v0.3.md).

## v0.2 — 2026-12-19

Expanded the open ~8–9 µm 3D ink label dataset to all 5 eligible non-holdout scrolls (17 segments, 5,646 cubes) with side-by-side comparison figures.
