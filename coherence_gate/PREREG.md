# PREREG — Local neighbour-orientation coherence (C_r) of corneal nerves

Written 2026-12-29, before any C_r was computed on real data. Committed to git
(local repo in this directory) and SHA-256 hashed into `results/prereg_sha256.txt`
before step 2 starts. Anything not specified here and added later is labelled
**POST HOC** in every report.

## Question
Does local neighbour-orientation coherence C_r carry information about diabetic
status beyond nerve length density and tortuosity? No neural network is trained.

## Data (read only)
`/workspace/datasets/corneal_ccm/Dataset/`
- `annotations/*.png` (410 binary nerve masks, 384x384, values {0,255}) — the
  only image input for all primary analyses. Raw `images/` are not used.
- `re-annotations/*.png` (20 masks) — secondary agreement analysis only (§S2).
- `data.xlsx` sheets `Subjects`, `Images`. Subject key = (`Set ID`, `Subject ID`).
  Diabetic status = `Healthy` column of the `Subjects` sheet (coding confirmed by
  the data-auditor; diabetic = not healthy).

### Blinding
- `src/data_index.py` returns, per image, only `Filename, Set ID, Subject ID,
  Image ID`. All other columns (including `Healthy` and clinical labs) are dropped
  at read time. Steps 1–4 and the feature pipeline use only this module.
- `src/labels.py` is the only code allowed to read `Healthy`; it is imported only by
  step 5/6 code, and only after `results/gate.json` exists with `"pass": true`.
- The data-auditor publishes group counts only (no per-image or per-subject labels).
  Its script `src/audit.py` is the single exception that reads `Healthy` before the
  gate; it outputs only aggregate counts (subjects per Set x status) and writes no
  file that joins labels to images or subjects.

## Feature pipeline (per mask)
1. Binarise: pixel > 127. Skeletonise with `skimage.morphology.skeletonize`.
2. **Components**: 8-connected components of the full skeleton (junction pixels
   included). A component is *retained* if the total spline arc length of its
   sampled segments (step 4) is >= 20 px. Non-retained components are ignored
   everywhere (neither p nor q).
3. **Segments**: split the skeleton at junction pixels (8-neighbour degree >= 3),
   junction pixels removed; each remaining 8-connected branch is ordered into a path
   (code copied from `proj26/.../src/geometry.py::extract_skeleton_segments`).
   Each segment inherits the component label of its pixels.
4. **Spline + sampling**: segments with < 4 pixels or path length < 10 px are not
   sampled. Otherwise fit `scipy.interpolate.splprep([x, y], u=s, k=3,
   s=4.0*n_points, per=closed)`, where x = column, y = row, s = cumulative pixel
   path length (copied from `proj26/.../src/metrics.py::_fit_segment_spline`;
   on fit failure the segment is not sampled). Let L = s[-1], n = max(1, round(L)).
   Sample points at u_j = (j + 0.5) L / n, j = 0..n-1. For each sample:
   position (x, y) = splev(u_j); tangent (dx, dy) = splev(u_j, der=1);
   **theta = atan2(dy, dx) mod pi**; **weight w = hypot(dx, dy) * L / n**
   (local arc length).
5. **Eligibility (edge rule)**: a sample p is eligible at radius r iff
   r <= x <= (W-1) - r and r <= y <= (H-1) - r (the r-disk lies inside the image).
   Only eligible samples are used as p. Any sample (eligible or not) can be a q.
6. **Neighbours**: for p, candidate neighbours are samples q with
   ||q - p|| <= r (Euclidean) and comp(q) != comp(p) (**no self-component,
   hence no self-neighbour**). Rank the other components present by their minimum
   distance to p (ties broken by component label ascending).
   If fewer than K distinct other components are present, p is **uncovered**
   (skipped). Otherwise the neighbour set N_K(p) = all candidate q belonging to
   the K nearest other components.
7. **C_r(p)** = | sum_{q in N_K(p)} w_q exp(2i(theta_q - theta_p)) | / sum w_q.
   Note: because |e^{-2i theta_p}| = 1, C_r(p) equals the weighted doubled-angle
   resultant length of the neighbours themselves; theta_p only enters the
   secondary alignment A_r below.
8. **Image level**: C_r(image) = sum_p w_p C_r(p) / sum_p w_p over covered eligible
   p. **Coverage** = sum of w_p over covered eligible p / sum of w_p over eligible p.
   If an image has no covered p, C_r(image) = NaN (counted and reported); its
   coverage is 0 (or NaN if it has no eligible p; NaN coverage counts as 0 for the
   median-coverage gate).
9. **Secondary alignment** A_r(p) = Re( sum w_q exp(2i(theta_q - theta_p)) ) / sum w_q,
   aggregated identically. Reported, never used for the gate.

### Null model
200 draws per image. In each draw, every retained component independently gets
phi ~ U[0, 2pi) and a new centroid ~ U[0, W) x U[0, H). Its samples are rotated by
phi about the component's weight-weighted centroid (x' = cx + cos(phi)(x-cx) -
sin(phi)(y-cy), y' = cy + sin(phi)(x-cx) + cos(phi)(y-cy)), theta' = (theta + phi)
mod pi, then translated to the new centroid and **wrapped toroidally**
(x' mod W, y' mod H) so that every sample, its weight and the image's total length
are preserved. Steps 5–8 are then applied unchanged (non-periodic Euclidean
distance). Null mean = mean over draws of C_r(image) (draws with NaN are dropped
and counted). RNG: `numpy.random.default_rng(SeedSequence([42, int(file_stem)]))`,
one stream per image, shared across all r and K (same 200 configurations for all
settings). **Reported metric: dC_r = C_r(image) - null mean.**

### Grid
r in {20, 40, 80} px; K in {1, 3, 5}. **Primary: r = 40, K = 3, metric dC.**
All 9 settings are reported for every analysis, favourable or not.

### Covariates (per image)
- **Length density** LD = sum of 8-connected pixel path lengths of all skeleton
  segments (no minimum length) / (H*W) [px / px^2].
- **Tortuosity** T = length-weighted mean of spline mean absolute curvature over
  segments with path length >= 20 px, s_per_point = 4.0 (copied
  `compute_segment_metrics`; this metric had ICC(2,1) 0.978 for rotation stability
  in proj26).
- n_components = number of retained components; coverage (per r, K).

Subject-level values = unweighted mean over that subject's images with non-NaN
value.

## Steps and agents (in order; each writes `results/<step>_report.md`)
0. This file.
1. **data-auditor** — counts of images, subjects per Set and per diabetic status
   (group counts only), images per subject, licence.
2. **metric-builder** — implements the pipeline and null; synthetic tests via the
   full raster→skeleton→spline path: (a) parallel lines → C = 1 (tolerance
   >= 0.99); (b) many short segments with uniformly random orientations → low C
   (image C < 0.35 and |dC| < 0.1); (c) rotation invariance: rotating the
   synthetic mask by 90/180/270 deg changes C by <= 0.01 and by 30/45 deg (with
   r-disk rule) by <= 0.03; (d) density change with fixed geometry: parallel lines
   at spacings 10/20/30 px keep C >= 0.99 while coverage changes; resampling the
   same geometry at 0.5 px vs 1 px spacing changes C by <= 0.01 (arc-length
   weighting). Also: null on parallel lines gives dC > 0.3. Unit tests for
   angle wrapping (theta and theta + pi identical) and self-component exclusion.
3. **independent-verifier** — has not written the code. Reimplements C_r,
   coverage and the null from this file alone, without reading the metric-builder's
   C_r code, on 20 images = `sorted(filenames)` indexed by
   `numpy.random.default_rng(42).choice(410, 20, replace=False)`.
   **Match criterion**: for every (image, r, K): |diff| <= 0.02 on C_r(image),
   |diff| <= 0.02 on coverage, |diff| <= 0.02 on null mean (its own null RNG is
   allowed). Then reviews the builder's code for self-neighbour, edge,
   angle-wrapping and label-leak errors. **Any mismatch or confirmed error blocks
   step 4** until the root cause is fixed and the comparison re-run; every such
   fix is logged as a deviation.
4. **reliability** (BLIND; uses `data_index.py` only), all 410 images, both Sets:
   - between-subject spread: SD and IQR of subject means; between/within SD ratio;
   - **ICC(1,1)** one-way random effects, unbalanced (n0 = (N - sum n_i^2/N)/(k-1)),
     subjects with >= 2 valid images; 95% CI from 1000 subject-cluster bootstraps
     (seed 42);
   - Spearman rho of dC with LD and with T, at image level and subject level
     (also with coverage and n_components, descriptive);
   - coverage distribution (median, IQR), fraction of eligible length, NaN images.
   Reported for all 9 (r, K), plus raw C and null mean.
5. **clinical** (only if GATE passes) — Set 2 only, one row per subject.
   Logistic regression (sklearn, L2, C = 1.0, lbfgs, features standardised inside
   each training fold). M0: LD + T. M1: LD + T + dC. Repeated stratified 5-fold
   (50 repeats, seeds 42..91); per repeat AUC of pooled out-of-fold predictions;
   report mean AUC(M0), AUC(M1), dAUC = AUC(M1) - AUC(M0).
   **Bootstrap CI**: 1000 stratified (by class) subject resamples (seed 42); each
   resample re-runs 10 repeats of `StratifiedGroupKFold(5)` with groups = original
   subject id (duplicates never split across train/test), refitting both models;
   95% percentile CI of dAUC. Primary claim "C_r adds information" iff
   lower CI bound of dAUC > 0 at the primary setting. Other settings: same, reported.
   If either class in Set 2 has < 20 subjects, step 5 is **descriptive only**
   (numbers reported, no inferential claim).
6. **red-team** — tries to explain any effect by density, coverage, image count or
   Set: (a) rerun step 5 with M0' = LD + T + coverage + n_components and
   M1' = M0' + dC; (b) Spearman of subject dC with images per subject, and step 5
   with n_images added to both models; (c) Set 1 vs Set 2 dC (Mann–Whitney, blind
   to status); (d) step 5 using raw C instead of dC, and the null mean alone.

## GATE (primary r = 40, K = 3, metric dC; decided by step 4 before labels are read)
Continue to step 5 only if all hold:
- ICC(1,1) point estimate >= 0.5;
- |Spearman rho(dC, LD)| < 0.7 at image level **and** at subject level;
- median coverage over all 410 images >= 0.50.
Otherwise STOP after step 4 (steps 5–6 are not run) and report.
The decision is written to `results/gate.json` before any label is read.

## Rules
- No threshold, grid, primary setting or model changes after seeing results.
- Additions after results are seen are labelled POST HOC.
- All r and K are reported, including unfavourable ones.
- `results/REPORT.md` ends with: what was shown, what was not, deviations.

## Secondary (pre-registered, non-gating)
S1. A_r (alignment) reliability, same statistics as step 4.
S2. Re-annotation agreement: for the 20 re-annotated images, dC/C/coverage from
    `re-annotations/` vs `annotations/` (absolute difference, Spearman), step 4.
