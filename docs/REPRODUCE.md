# Reproduce the baseline table

One machine, six commands. CPU stub tests need no GPU.

```bash
1. python -m pip install -e ".[dev]"
2. cgl doctor
3. cgl data register vt --out artifacts/registry/vt.json
4. cgl splits make --config configs/smoke.yaml
5. cgl run --config configs/smoke.yaml
6. cgl report --runs <run_id> --acknowledge-provisional --out artifacts/report/report.json
```

Notes:

- `cgl run` prints the `run_id`. Re-run `cgl resume <run_id>` after a Colab/Kaggle kill.
- Put real datasets under the cache path and set `data_root` in the config. Loaders
  are stubs until data is downloaded; `cgl splits make` falls back to a clearly marked
  synthetic scaffold manifest when data is absent.
- Every standards threshold is **provisional** until ISO 4628-3:2024 is purchased.
  `acknowledge_provisional: true` in the config (or `--acknowledge-provisional`)
  is required before `cgl report` writes a final report.
- Preview a matrix cost without running: `cgl matrix plan --config configs/matrix.yaml`
  (refuses when estimated GPU-hours exceed the 30 h budget).
- Dashboard: `cgl dash` (requires `pip install streamlit`).
- Tests: `pytest -q`.
