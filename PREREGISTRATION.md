# Pre-Registration — CoatingGrade Lab

**Status:** skeleton; freeze with a timestamped commit before any test-set run.
**Scope:** public proxy data only. No claim of defence-platform validity.

## Research questions (frozen)

- **RQ1 — Metric validity:** Do detection metrics (mIoU / Dice) predict grading trustworthiness (grade MAE / QWK)? Report Spearman ρ with group-bootstrap CI, Kendall τ, and leave-one-model-out sensitivity.
- **RQ2 — Human noise floor:** How close are models to rater agreement? Argue from ASTM D610 §7.1 ("No precision or bias statement can be made for this test method") and ISO 4628-3:2024 §1. Report Fleiss' κ, Krippendorff's α, pairwise QWK.
- **RQ3 — Shift degradation:** How do models degrade under `holdout_colour`, `holdout_chemistry`, `holdout_resolution`, `wet_vs_dry`?
- **RQ4 — Risk control:** Can conformal risk control bound the under-grading rate, and where does the guarantee break under shift?
- **RQ5 (stretch, drop first):** Does longitudinal imaging allow earlier detection than single images?

## Hypotheses (directional, not numeric targets)

- **H1 (architecture):** A small trainable stride-4 high-resolution branch fused with frozen foundation features beats the frozen-only MUST_BEAT baseline on thin-crack segmentation. If false, report it.
- **H2 (RQ1):** Detection-metric rank does not equal grading-error rank. Models with similar mIoU can differ materially in grade MAE, especially at threshold boundaries.
- **H3 (RQ4):** Grade-level conformal control holds its under-grading bound on held-out groups from the same conditions, and degrades measurably under held-out colour/chemistry/resolution/wet-vs-dry shift.

## Target alpha values

- Primary: `alpha = 0.05` (under-grading bound, indicator/weight loss with `beta >= 1`, default `beta = 1.0`).
- Secondary: `alpha = 0.10`.
- `B = 1 + beta`; a calibration set must satisfy `alpha >= B/(n+1)` or the run raises (vacuous guarantee guard).
- K for grade distributions: default 10; ablation K ∈ {1, 5, 10, 20}.

## Split policy

- **Group-level only.** Split unit is `group_id` (explicit field → source report/detail → panel/coating id → image hash fallback, logged). Image-level splitting is forbidden.
- Three disjoint splits: `train` / `calibration` / `test`; manifests are immutable JSON and training reads only the manifest.
- Leakage assertions run before any training and fail loudly: zero group overlap, perceptual-hash near-duplicate check across splits, augmented-variant check.
- VT: re-split by source structural detail (published 396/44 split is random and leaks).
- Zhoushan: unaugmented images only; augmented variants never straddle splits.
- MaVeCoDD: qualitative-only; never in a metric table.
- Bootstrap resamples groups (B = 2000), not images. Effective sample size = number of groups.
- Named shift splits are group-level exclusions: `holdout_colour`, `holdout_chemistry`, `holdout_resolution`, `wet_vs_dry`.

## Protocols and controls

- Mask-first: grade = deterministic function of measured defect area (ISO 4628-3 Table 1 / Method 2; ASTM D610 §5.3/§5.5). No learned severity head. Grade space is rusting-only; blistering/cracking/flaking are separate tasks and never pooled.
- Every standards threshold carries provenance `{standard, edition, table, method, values_hash}`. Current values are **provisional** until ISO 4628-3:2024 is purchased; `acknowledge_provisional=true` is required before a final report. Ri 5 upper anchor 35 % is `HIGH_IMPACT_UNVERIFIED`.
- Equal tuning budget per model (same trials and epoch cap); ≥5 seeds per cell; all seeds reported; no best-seed selection; no early stopping on test.
- Test set access is gated: evaluate only after calibration is frozen, with `final=true`, and log the access.
- Conformal loss for any safety claim: `L = 1[y ∉ [l,u]] + beta·1[y > u]`, `beta ≥ 1`. Divergence-based loss is ablation-only and marked `not_a_probability_guarantee`.
- Track A (head-to-head reimplemented methods) and Track B (vendor self-reported, `reproduced: false`) never share a table, axis, or ranking.
- Negative results are reported, including failed H1 and broken conformal guarantees under shift.
