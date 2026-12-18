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
| `scrollprize/stos` (local `eval_ink3d.py` reproduction) | Zero-shot 3D | *Pending GPU run* | *Pending GPU run* | Queued on local ROCm runner (`results/g0_stos_official.json`) |
| `stos_9um_exp2` (fine-tuned on PHerc0139 9.362 µm) | Fine-tuned 3D | *Pending GPU run* | *Pending GPU run* | Queued on local ROCm runner (`results/g0_stos_exp2.json`) |
| `scrollprize/ink_3d_dino_guided` (128³ EMA) | Zero-shot 3D | *Pending GPU run* | *Pending GPU run* | Queued on local ROCm runner (`results/g0_dino_official.json`) |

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
