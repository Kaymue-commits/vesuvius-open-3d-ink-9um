# Held-Out 3D Ink Benchmark Protocol (PHerc0841, 9.366 µm)

## Why a Standardized Cross-Scroll Benchmark Matters
Single-scroll validation splits (such as holding out chunks from `PHerc0139`) overestimate generalization and hide overfitting. For example, fine-tuning `scrollprize/stos` on 1,124 `PHerc0139` 9.362 µm chunks peaks at `0.6131` same-scroll validation AUC (step 6,000) before dropping to `0.5846` by step 40,000 (see `results/pherc0139_baselines.json`).

Following `ScrollPrize/villa` PR #2877 (`surface_benchmark.py`), we evaluate 3D ink models on **PHerc0841** (`20250821151531-9.366um-1.2m-113keV-masked.zarr`), which is:
- Outside `stos`'s training scrolls,
- Outside all 13 Grand Prize / 3D Ink Detection Prize holdout scrolls,
- Strictly excluded from our `vesuvius-open-3d-ink-9um` training manifest.

## Evaluation Points & Metrics (`scripts/eval_ink3d.py`)
- **Points**: The 6 default 5 mm tiles across 3 overlapping segments (`w00`: 30,905 pts, `auto_grown_...896`: 18,750 pts, `auto_grown_...405`: 10,558 pts; **60,213** strict points total), mapped from the 2.403 µm organizer `20260918` canvas to the 9.366 µm scan via the exact half-cell `canvasmap` grid resample.
- **Metrics** (unit-tested via `python scripts/eval_ink3d.py --self-test`):
  1. **Point AUC**: Exact Mann-Whitney ROC AUC at mesh offset `0`.
  2. **Band-Max AUC (`k=1..4`)**: Maximum predicted probability along the mesh normal over offsets `-k..+k` voxels at 9.366 µm (`k=4` corresponds to ±37.5 µm, ~0.4 sheet spacing).
  3. **Dice@0.5 & Best-Threshold Dice**: Volumetric/surface overlap at fixed 0.5 and swept threshold.
  4. **Longest-Stroke & Readability Proxy**: Connected-component max span (`max_stroke_span_px`), 1D run length (`max_1d_run_px`), and character-sized blob chain length (`max_char_run`).

## Reference & Measured Baseline Tables

### 1. PHerc0841 Held-Out Benchmark (9.366 µm, 6 Default Tiles, 60,213 Strict Points)

| Model | Mode | Point AUC (Mean) | Band-Max AUC ±4 (Mean) | Source |
|---|---|---:|---:|---|
| `scrollprize/stos` (`stos-25.57m-linear-fs4.pt`) | Zero-shot 3D | 0.550 | 0.546 | Upstream reference (`ScrollPrize/villa` PR #2877) |
| Reader V3 (2D surface render) | 2D reference | 0.875 | — | Upstream reference (`ScrollPrize/villa` PR #2877) |
| `scrollprize/stos` (local `eval_ink3d.py` reproduction) | Zero-shot 3D | 0.55057 | 0.54576 | Measured locally, ROCm runner (`results/g0_stos_official.json`, 47.3 s) |
| `stos_9um_exp2` (fine-tuned on PHerc0139 9.362 µm) | Fine-tuned 3D | 0.55329 | 0.55674 | Measured locally, ROCm runner (`results/g0_stos_exp2.json`, 40.7 s) |
| `scrollprize/ink_3d_dino_guided` (128³ EMA) | Zero-shot 3D | 0.59790 | 0.59545 | Measured locally, ROCm runner (`results/g0_dino_official.json`, 884.9 s) |

### 1b. Measured PHerc0841 Details (per segment, from `results/g0_*.json` and `results/g0_*.csv`)

All three runs used the same 60,213 strict points on the locally downloaded PHerc0841 9.366 µm zarr v2 store (level 0, 128³ chunks, uint8).

**Per-segment point AUC / band-max AUC (±4 voxels)**

| Model | `w00` (30,905 pts) | `auto_grown_…896` (18,750 pts) | `auto_grown_…405` (10,558 pts) | Mean |
|---|---:|---:|---:|---:|
| `scrollprize/stos` (local `eval_ink3d.py` reproduction) | 0.50316 / 0.49535 | 0.56212 / 0.55009 | 0.58643 / 0.59183 | 0.55057 / 0.54576 |
| `stos_9um_exp2` (fine-tuned on PHerc0139 9.362 µm) | 0.53580 / 0.53279 | 0.58869 / 0.58942 | 0.53537 / 0.54802 | 0.55329 / 0.55674 |
| `scrollprize/ink_3d_dino_guided` (128³ EMA) | 0.51434 / 0.50391 | 0.70480 / 0.71151 | 0.57455 / 0.57094 | 0.59790 / 0.59545 |

**Mean over segments: band-max AUC by half-width, Dice, runtime**

| Model | BM k=1 | BM k=2 | BM k=3 | BM k=4 | Point best Dice | Band-max best Dice | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scrollprize/stos` (local `eval_ink3d.py` reproduction) | 0.54859 | 0.54708 | 0.54625 | 0.54576 | 0.42971 | 0.42973 | 47.3 |
| `stos_9um_exp2` (fine-tuned on PHerc0139 9.362 µm) | 0.55489 | 0.55615 | 0.55671 | 0.55674 | 0.42570 | 0.42530 | 40.7 |
| `scrollprize/ink_3d_dino_guided` (128³ EMA) | 0.59756 | 0.59614 | 0.59515 | 0.59545 | 0.44343 | 0.44719 | 884.9 |

**Stroke / readability proxy per segment (band-max; point-level values in the JSON)**

| Model | Segment | max_stroke_span_px | max_1d_run_px | max_char_run |
|---|---|---:|---:|---:|
| `scrollprize/stos` (local `eval_ink3d.py` reproduction) | `w00` | 374.98 | 141 | 0 |
| `scrollprize/stos` (local `eval_ink3d.py` reproduction) | `auto_grown_…896` | 143.59 | 104 | 0 |
| `scrollprize/stos` (local `eval_ink3d.py` reproduction) | `auto_grown_…405` | 147.08 | 104 | 0 |
| `stos_9um_exp2` (fine-tuned on PHerc0139 9.362 µm) | `w00` | 374.98 | 208 | 0 |
| `stos_9um_exp2` (fine-tuned on PHerc0139 9.362 µm) | `auto_grown_…896` | 143.59 | 104 | 0 |
| `stos_9um_exp2` (fine-tuned on PHerc0139 9.362 µm) | `auto_grown_…405` | 147.08 | 104 | 0 |
| `scrollprize/ink_3d_dino_guided` (128³ EMA) | `w00` | 374.98 | 208 | 1 |
| `scrollprize/ink_3d_dino_guided` (128³ EMA) | `auto_grown_…896` | 132.44 | 65 | 4 |
| `scrollprize/ink_3d_dino_guided` (128³ EMA) | `auto_grown_…405` | 147.08 | 84 | 1 |

**Calibration notes**

- The local reproduction of `scrollprize/stos` gives mean point AUC 0.55057 and mean band-max AUC (±4) 0.54576, consistent with the upstream PR #2877 reference (0.550 / 0.546).
- Same-scroll fine-tuning on PHerc0139 (`stos_9um_exp2`) barely moves the held-out PHerc0841 score (point AUC 0.55329), consistent with the single-scroll overfitting seen on PHerc0139 validation.
- `ink_3d_dino_guided` is the strongest of the three 3D baselines on the held-out scroll (point AUC 0.59790), but still well below the 2D Reader V3 reference (0.875).
- Local I/O: the runs read the local zarr store through a small local-only `vc_reader` shim (the compiled upstream `vc_reader` extension was not available on the runner); the shim only opens local paths with `zarr.open`.
- `scripts/eval_ink3d.py` includes a float32 fix for the dino input: `np.percentile` returns float64 under NumPy 2.x, which caused a dtype mismatch with bfloat16 weights; inputs are now cast to float32.

### 2. PHerc0139 Same-Scroll Baseline (9.362 µm, 105 Val Chunks, 4,029,119 Val Voxels)
Directly measured from `results/pherc0139_baselines.json`:

| Model | Val AUC (Pooled) | Val AUC (Chunk Mean) | Notes |
|---|---:|---:|---|
| `scrollprize/stos` zero-shot | 0.4624 | 0.4644 | Tested at spacing 1.0 and 3.9025 (identical) |
| `stos_9um_exp2` EMA (best step 6,000) | 0.6131 | 0.5705 | Student peak 0.6194 at step 6,000 |
| `stos_9um_exp2` EMA (final step 40,000) | 0.5846 | 0.5359 | Overfitting on single-scroll training data |

## Community Leaderboard Submission
To score any 3D ink model (or crop-internal surface + 2.5D reader pipeline) on the exact same points and submit to this leaderboard:
```bash
python scripts/eval_ink3d.py --self-test
python scripts/eval_ink3d.py --mode pred-npz --pred-npz your_preds.npz --out-json results/my_model.json --out-csv results/my_model.csv
```
Open a PR adding your `results/<model>.json` and model card / training-scroll compliance list.
