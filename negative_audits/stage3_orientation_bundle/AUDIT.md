# Phase 0 — Repository, Data, and Hardware Audit

- **Previous Experiments (Untouched)**:
  - `r1_connection_ccm/` (commit `474eef255540a378a5a453131df95d4bf264b648`)
  - `r1_1_connection_audit/`
  - `stage2_learned_transport/` (commit `3e933f41f717f07dd51fcc5239c86c130e8032ee`)
- **Dataset** (`<CCM_SEG_DATASET_DIR>`, via `r1_connection_ccm/dataset_manifest.csv`):
  - `410` images (`384x384`), `410` paired expert binary masks (`{0, 255}`), `0` missing/mismatched files.
  - `88` unique `(Set ID, Subject ID)` participants.
  - Intensity preprocessing: grayscale conversion (`L`), normalized to `[0, 1]`.
- **Subject-Disjoint Split** (preserved from `r1_connection_ccm/split_manifest.csv`, `seed=2026`):
  - `train`: `62` subjects (`271` images)
  - `val`: `13` subjects (`60` images)
  - `test`: `13` subjects (`79` images)
- **Hardware & Environment**:
  - Python `python` (`torch 2.14.0+cu130`).
  - GPU: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6.11 GB` VRAM).
