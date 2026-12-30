# Phase 0 — Repository, Data, and Environment Audit

- **Previous Experiments**:
  - `r1_connection_ccm/` (commit `474eef255540a378a5a453131df95d4bf264b648`)
  - `r1_1_connection_audit/`
  - Both directories remain unmodified.
- **Dataset** (`<CCM_SEG_DATASET_DIR>`, via `r1_connection_ccm/dataset_manifest.csv`):
  - `410` images (`384x384` RGB/grayscale), `410` paired expert binary masks (`{0, 255}`), `0` missing or mismatched files.
  - `88` unique `(Set ID, Subject ID)` participants (`Set ID` 1 & 2 reuse integer IDs).
- **Subject-Disjoint Split** (preserved unchanged from `r1_connection_ccm/split_manifest.csv`, `seed=2026`):
  - `train`: `62` subjects (`271` images)
  - `val`: `13` subjects (`60` images)
  - `test`: `13` subjects (`79` images)
  - Zero subject overlap between splits verified.
- **Environment & Hardware**:
  - Python `python` (`torch 2.14.0+cu130`).
  - GPU: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6.11 GB` VRAM).
- **Audit Conclusion**: Data, splits, annotations, and GPU environment are valid for Stage 2 CCM nerve segmentation.
