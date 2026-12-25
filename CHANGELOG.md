# Changelog

## v0.3 — 2026-12-25 (UTC+8, Asia/Shanghai)

Phase 2 frozen `reader-v3` + `reader-v4` 3D ink breakthrough on held-out `PHerc0841` (all 3 segments).

- Best mean Point AUC **`0.80668`** (`ens_v3_50_v4_50` and `ens50_relu025_p15`), **`+0.02171`** over `Exp-C rev` `0.78497`, **`+0.01681`** over Phase 1 `0.78987`.
- Zero-mesh monotone sharpening `ReLU(p - 0.25)^1.5` keeps mean Point AUC at `0.80668` while raising `±3` slab mass from `31.67%` to `39.84%` and cutting `±8..12` neighbor leakage from `35.39%` to `25.72%`.
- Compliance recorded for the run: 100% frozen official checkpoints (`reader-v3`, `reader-v4`), zero fine-tuned `ft0800` checkpoints, zero external mesh/segmentation.
- Added reproducible Phase 1 / Phase 2 scripts under `scripts/ink3d/` (machine-local default paths replaced by relative defaults; every path remains overridable on the command line). `scripts/ink3d/phase2/eval_phase2.py` is included because `eval_phase2_final.py` imports it.
- Added `figures/phase2_compare_*.png`, `results/phase2/summary_phase2_final.json`, and [`RESULTS_v0.3.md`](RESULTS_v0.3.md).

## v0.2 — 2026-12-19

Expanded the open ~8–9 µm 3D ink label dataset to all 5 eligible non-holdout scrolls (17 segments, 5,646 cubes) with side-by-side comparison figures.
