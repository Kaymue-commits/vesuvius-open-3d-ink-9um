# Data & Upstream License Matrix

| Artifact | License | Source / Attribution |
|---|---|---|
| Harvesting, evaluation, and verification code (`scripts/`) | **MIT** | Original code in this repository (`LICENSE`). Half-cell `canvasmap` grid formula follows C. Thomas & S. Chicoineau / `ScrollPrize/villa` PR #2877 (MIT). |
| Derived 3D label manifests & sample cubes (`data/`) | **CC BY-NC 4.0** | Derived from Vesuvius Challenge Open Data (`vesuvius-challenge-open-data` S3 bucket: CT volumes, `.tifxyz` meshes, and `20260918` organizer ink labels). Non-commercial research use only, matching upstream data terms. |
| Evaluated baseline checkpoints (`scrollprize/stos`, `scrollprize/ink_3d_dino_guided`) | **MIT** | Official Vesuvius Challenge Hugging Face checkpoints. Weights are not redistributed in this repository; download directly from Hugging Face. |

## Holdout & Confidentiality Compliance
- **Zero Grand Prize / 3D Ink Detection Prize holdout scrolls**: All 13 reserved scrolls (`PHerc0125`, `PHerc0191`, `PHerc0211`, `PHerc0257`, `PHerc0268`, `PHerc0358`, `PHerc0800`, `PHerc0813`, `PHerc0826`, `PHerc1203`, `PHerc1218`, `PHerc1447`, `PHerc1545`) are hardcoded into `HOLDOUT_SCROLLS` in `scripts/harvest_9um_3d_labels.py` and verified absent by `scripts/verify_repo.py`.
- **PHerc0841 held-out anchor**: `PHerc0841` is excluded from the training manifest and reserved strictly for held-out evaluation.
- **PHercParis4 excluded**: `PHercParis4` is excluded from this dataset.
