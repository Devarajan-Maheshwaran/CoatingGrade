# Reproduce the baseline table

One machine, six commands. CPU stub tests need no GPU.

```bash
1. python -m pip install -e ".[dev]"
2. cgl doctor
3. cgl data register vt --out artifacts/registry/vt.json
4. cgl splits make --config configs/vt.yaml
5. cgl run --config configs/vt.yaml
6. cgl report --runs <run_id> --acknowledge-provisional --out artifacts/report/report.json
```

Notes:

- `cgl run` prints the `run_id`. Re-run `cgl resume <run_id>` after a Colab/Kaggle kill.
- Put real datasets under the cache path and set `data_root` in the config. Loaders
  raise `DatasetNotAvailable` with the expected path and download instructions when
  data is absent. There is no synthetic fallback in `cgl splits make`.
- Every standards threshold is **provisional** until ISO 4628-3:2024 is purchased.
  `acknowledge_provisional: true` in the config (or `--acknowledge-provisional`)
  is required before `cgl report` writes a final report.
- Preview a matrix cost without running: `cgl matrix plan --config configs/matrix.yaml`
  (refuses when estimated GPU-hours exceed the 30 h budget).
- Dashboard: `cgl dash` (requires `pip install streamlit`).
- Tests: `pytest -q`.

## VT split correction (FR-S-6)

The published VT Corrosion CS split is **random**: 396 training / 44 test images.
It is not grouped by bridge or structural detail. Patches from the same detail can
straddle train and test, so the published split is not safe for conformal
calibration or any reported metric.

M1 re-splits VT **by source structural detail** (source report + detail id). The
group resolution order is:

1. explicit `group_id` field,
2. source report/detail metadata (`source_report`, `detail_id`),
3. panel/coating id,
4. sha256 image-hash fallback (logged, never silent).

`cgl splits make --config configs/vt.yaml` writes an immutable JSON manifest at
`artifacts/manifests/vt_seed0.json`. The manifest records the correction in its
notes and records effective n as **GROUP count** (`effective_n`, plus
`effective_n_by_split` and per-split `n_groups`), never as image count.

## Models (M2)

- All model adapters implement one `Segmenter` interface: `predict`, `predict_batch`, `probs`.
- Frozen DINOv2 ViT-S/14 with linear or UperNet head is the `MUST_BEAT` baseline.
- Equal-budget tuning: every model gets the same `tuning_budget.trials` and `tuning_budget.epochs` cap.
- Fixed resolution: `resolution` and `eval_resolution` must match (512 crops in shipped configs). No test-time image shrinking is allowed.
- AMP parity: each run logs FP16-vs-FP32 `max_prob_diff` and `metric_delta` in `metrics.json` and `runs/<run_id>/amp_parity.json`.
- CPU quick run: `cgl run --config configs/dinov2_linear_vt.yaml`.

## Conformal risk demo (M4)

Run the exchangeable-vs-shifted CRC demo:

```bash
python scripts/demo_conformal_shift.py
```

It reports both outcomes: empirical risk below alpha on the exchangeable test split, and higher risk on the deliberately shifted test split.

## Datasheets

Generate a `datasheet.md` from registry fields for one dataset or all datasets:

```bash
cgl data datasheet vt
cgl data datasheet --all --out datasheets
```

The generated datasheet includes licence, image count, annotation type,
`label_standard`, known leakage risk, download URL and sha256 status. Registry
sha256 values are recorded on download (`cgl data register <name> --file <archive>`);
they are not invented when the source publishes no checksum.
