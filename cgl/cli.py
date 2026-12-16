"""CoatingGrade Lab command line interface: cgl.

Commands: doctor, data register, splits make, run, resume, train, eval,
conformal, matrix plan, report, dash.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import warnings
from pathlib import Path
from typing import Any

from cgl import __version__
from cgl.data.errors import DatasetNotAvailable
from cgl.data.registry import (
    REGISTRY,
    default_data_root,
    get_dataset,
    list_datasets,
    write_datasheet,
    write_registry_entry,
)
from cgl.grade import thresholds as T
from cgl.report.provenance_ledger import (
    build_provenance_ledger,
    require_acknowledge_provisional,
)
from cgl.report.recompute import recompute_run_metrics
from cgl.report.summary import render_summary, write_report_artifacts
from cgl.report.tables import build_report
from cgl.run.artifact_store import LocalArtifactStore, make_artifact_store
from cgl.run.config import (
    DEFAULT_GPU_BUDGET_HOURS,
    MAX_VRAM_GB,
    MatrixSpec,
    RunConfig,
    load_config,
    load_matrix_spec,
)
from cgl.run.runner import InterruptedRun, Runner
from cgl.splits.assertions import run_leakage_suite
from cgl.splits.group_split import make_group_split
from cgl.data.sample import Sample


def _cmd_doctor(_args: argparse.Namespace) -> int:
    print(f"CoatingGrade Lab cgl {__version__} — doctor")
    print(f"python: {platform.python_version()} ({sys.executable})")
    print(f"platform: {platform.platform()}")
    versions: dict[str, str] = {}
    for mod in ("numpy", "yaml", "pydantic", "pytest"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "installed")
        except Exception:
            versions[mod] = "MISSING"
    print("packages: " + ", ".join(f"{k}={v}" for k, v in versions.items()))
    try:
        import torch  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        gpu = torch.cuda.get_device_name(0) if cuda_ok else "none (CPU mode)"
        vram = (
            f"{torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.1f} GB"
            if cuda_ok
            else "n/a"
        )
        print(f"torch: {torch.__version__}")
    except Exception:
        gpu = "none detected (torch not installed; CPU stub)"
        vram = "n/a"
        print("torch: not installed (CPU stub only)")
    print(f"gpu: {gpu}")
    print(f"vram: {vram} (config validation enforces <= {MAX_VRAM_GB} GB)")
    cache = Path("artifacts/cache")
    print(f"dataset cache: {cache.resolve()} exists={cache.exists()}")
    print("registry: " + ", ".join(f"{e.id}(sha256={'set' if e.sha256 else 'unverified-on-download'})" for e in list_datasets()))
    edition = T.ISO_RI_EDITION
    print(f"standards edition: ISO 4628-3 edition={edition} table={T.ISO_RI_TABLE} method=Method 1/2")
    if edition == "provisional" or T.PROVISIONAL:
        print("WARNING: PROVISIONAL standards thresholds — verify against purchased ISO 4628-3:2024.")
        hi = T.HIGH_IMPACT_UNVERIFIED
        print(
            f"HIGH_IMPACT_UNVERIFIED: iso_ri_5_upper_pct={hi['iso_ri_5_upper_pct']} — {hi['note']}"
        )
    return 0


def _cmd_data_register(args: argparse.Namespace) -> int:
    entry = get_dataset(args.name)
    out = args.out or f"artifacts/registry/{entry.id}.json"
    path = write_registry_entry(entry.id, out, file_path=args.file)
    print(json.dumps({"registered": entry.id, "entry_path": str(path), "sha256": entry.sha256}, indent=2))
    if entry.sha256 is None:
        print("sha256: null — not published by source; compute on download and register with --file.")
    return 0


def _cmd_data_datasheet(args: argparse.Namespace) -> int:
    names = args.name or []
    if args.all or not names:
        entries = list_datasets()
        out_root = Path(args.out) if args.out else Path("datasheets")
        written = [write_datasheet(e.id, out_root / e.id / "datasheet.md") for e in entries]
        for p in written:
            print(f"datasheet written: {p}")
        return 0
    out_arg = Path(args.out) if args.out else None
    for name in names:
        entry = get_dataset(name)
        if out_arg is None:
            out: Path | None = None
        elif len(names) == 1 and out_arg.suffix.lower() == ".md":
            out = out_arg
        else:
            out = out_arg / entry.id / "datasheet.md"
        path = write_datasheet(entry.id, out)
        print(f"datasheet written: {path}")
    return 0


def _samples_for_split(config: RunConfig) -> tuple[list[Sample], list[str]]:
    """Load real samples.  Never creates synthetic/mock dataset content."""
    root = Path(config.data_root) if config.data_root else default_data_root(config.dataset)
    if config.dataset == "vt":
        from cgl.data.loaders.vt import load_vt

        samples = load_vt(root)
    elif config.dataset == "zhoushan":
        from cgl.data.loaders.zhoushan import load_zhoushan

        samples = load_zhoushan(
            root,
            allow_augmented=config.allow_augmented,
            context=config.loader_context,
        )
    elif config.dataset == "icd4":
        from cgl.data.loaders.icd4 import load_icd4

        samples = load_icd4(root)
    else:
        # qualitative-only datasets (e.g. mavecodd) are rejected by RunConfig.
        raise ValueError(f"Dataset {config.dataset!r} is not loadable for splits")
    entry = get_dataset(config.dataset)
    notes = [f"loaded {len(samples)} samples from {root}"]
    if entry.split_correction:
        notes.append(f"SPLIT CORRECTION: {entry.split_correction}")
    if entry.published_split:
        notes.append(f"published_split: {entry.published_split}")
    return samples, notes


def _cmd_splits_make(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    try:
        samples, notes = _samples_for_split(cfg)
    except DatasetNotAvailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    manifest = make_group_split(
        samples,
        ratios=(0.6, 0.2, 0.2),
        seed=cfg.seed,
        dataset_id=cfg.dataset,
        notes=notes,
    )
    run_leakage_suite(manifest, samples)
    out = args.out or cfg.split_manifest or f"artifacts/manifests/{cfg.dataset}_seed{cfg.seed}.json"
    path = manifest.write(out)
    print(
        json.dumps(
            {
                "manifest": str(path),
                "manifest_hash": manifest.hash(),
                "dataset": cfg.dataset,
                "seed": cfg.seed,
                "effective_n": manifest.effective_n,
                "effective_n_unit": "group",
                "effective_n_by_split": manifest.effective_n_by_split,
                "groups": {k: len(v["groups"]) for k, v in manifest.splits.items()},
                "images": {k: len(v["images"]) for k, v in manifest.splits.items()},
                "leakage_assertions": "passed",
                "notes": notes,
            },
            indent=2,
        )
    )
    return 0


def _run_and_print(cfg: RunConfig, *, interrupt_at_step: int | None = None, run_id: str | None = None) -> tuple[int, dict[str, Any]]:
    store = make_artifact_store(cfg.artifact_store)
    runner = Runner(cfg, store, run_id=run_id, interrupt_at_step=interrupt_at_step)
    try:
        metrics = runner.run()
    except InterruptedRun as exc:
        print(f"INTERRUPTED: {exc}")
        print(f"run_id: {runner.run_id}")
        print("resume with: cgl resume " + runner.run_id)
        return 130, {}
    print(f"run_id: {runner.run_id}")
    print(f"status: {metrics.get('status')}")
    print(f"metrics: {runner.run_dir}/metrics.json ({store.root if hasattr(store, 'root') else ''})")
    if "grading" in metrics:
        print("grading: " + json.dumps(metrics["grading"], sort_keys=True))
    if "calibration" in metrics:
        print("calibration: lambda_hat=" + str(metrics["calibration"].get("lambda_hat")))
    if metrics.get("provenance", {}).get("edition") == "provisional":
        print("WARNING: PROVISIONAL standards thresholds used — verify against purchased standard.")
    return 0, metrics


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    code, _ = _run_and_print(cfg, interrupt_at_step=args.interrupt_at_step)
    return code


def _cmd_resume(args: argparse.Namespace) -> int:
    root = args.artifact_root or "artifacts"
    store = LocalArtifactStore(root)
    try:
        runner = Runner.from_store(store, args.run_id, interrupt_at_step=args.interrupt_at_step)
    except FileNotFoundError:
        print(f"ERROR: no saved run state for run_id={args.run_id!r} under {root}")
        return 1
    try:
        metrics = runner.resume()
    except InterruptedRun as exc:
        print(f"INTERRUPTED: {exc}")
        return 130
    print(f"resumed run_id: {args.run_id}")
    print(f"status: {metrics.get('status')}")
    print("metrics: " + json.dumps(metrics.get("grading", metrics.get("calibration", {})), sort_keys=True))
    return 0


def _cmd_stage(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    print(f"stage={args.command}")
    code, _ = _run_and_print(cfg)
    return code


def _cmd_matrix_plan(args: argparse.Namespace) -> int:
    spec, _base = load_matrix_spec(args.config)
    plan = spec.plan()
    print(json.dumps(plan, indent=2))
    if plan["refused"]:
        print(f"REFUSED: {plan['refusal_reason']}", file=sys.stderr)
        return 2
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    run_ids: list[str] = []
    for token in args.runs:
        run_ids.extend([x for x in token.split(",") if x])
    root = args.artifact_root or "artifacts"
    store = LocalArtifactStore(root)
    records: list[dict[str, Any]] = []
    acknowledged = bool(args.acknowledge_provisional)
    matrix_spec: MatrixSpec | None = None
    for rid in run_ids:
        if not store.exists(f"runs/{rid}/metrics.json"):
            print(f"ERROR: metrics not found for run {rid!r}", file=sys.stderr)
            return 1
        rec = store.get_json(f"runs/{rid}/metrics.json")
        # Recompute missing metrics from persisted predictions when available.
        if store.exists(f"runs/{rid}/predictions.jsonl") and (
            not rec.get("detection") or not rec.get("grading")
        ):
            try:
                recomp = recompute_run_metrics(store, rid)
                for key in ("detection", "grading", "grading_boundary_split", "conformal"):
                    if key not in rec or rec.get(key) is None:
                        rec[key] = recomp.get(key)
                rec["recomputed_from_predictions"] = True
            except Exception:
                pass
        records.append(rec)
        cfg_path = f"runs/{rid}/config.json"
        if store.exists(cfg_path):
            cfg = store.get_json(cfg_path)
            acknowledged = acknowledged or bool(cfg.get("acknowledge_provisional", False))
            if matrix_spec is None and isinstance(cfg.get("matrix"), dict):
                try:
                    matrix_spec = MatrixSpec.model_validate(cfg["matrix"])
                except Exception:
                    matrix_spec = None
    ledger = build_provenance_ledger(records)
    if ledger.has_provisional and not acknowledged:
        print(
            "ERROR: provisional thresholds present. Set acknowledge_provisional=true in the "
            "config (or pass --acknowledge-provisional) before writing a final report.",
            file=sys.stderr,
        )
        return 1
    require_acknowledge_provisional(ledger, acknowledged)
    report = build_report(records, matrix_spec=matrix_spec)
    out = args.out or "artifacts/report/report.json"
    artifacts = write_report_artifacts(report, out)
    summary_text = render_summary(report)
    print(f"report written: {out}")
    print(f"tables dir: {artifacts['tables_dir']}")
    print(f"companion: {artifacts['companion']}")
    print(f"summary: {artifacts['summary']}")
    print(
        json.dumps(
            {
                "n_track_a_runs": len(records),
                "track_a_tables": list(report["track_a"]["tables"].keys()),
                "track_b_disclaimer": report["track_b"]["disclaimer"],
                "track_b_reproduced": report["track_b"]["reproduced"],
                "provisional_warning": ledger.has_provisional,
                "summary_path": artifacts["summary"],
            },
            indent=2,
        )
    )
    print(summary_text)
    if ledger.has_provisional:
        print("WARNING: PROVISIONAL thresholds acknowledged; keep warning visible in every artifact and UI.")
    return 0


def _cmd_dash(_args: argparse.Namespace) -> int:
    try:
        import streamlit  # type: ignore  # noqa: F401
    except Exception:
        print("streamlit is not installed. Install it with: pip install streamlit", file=sys.stderr)
        print("Then run: cgl dash")
        return 1
    import subprocess

    app = Path(__file__).with_name("dashboard") / "app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cgl",
        description="CoatingGrade Lab — mask-first standards-based coating grading research platform",
    )
    p.add_argument("--version", action="version", version=f"cgl {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="check env, GPU, VRAM, dataset cache, standards edition")
    doctor.set_defaults(func=_cmd_doctor)

    data = sub.add_parser("data", help="dataset registry commands")
    data_sub = data.add_subparsers(dest="data_cmd", required=True)
    reg = data_sub.add_parser("register", help="verify checksum and write registry entry")
    reg.add_argument("name", choices=sorted(REGISTRY))
    reg.add_argument("--file", default=None, help="local file to checksum-verify")
    reg.add_argument("--out", default=None, help="registry entry JSON output path")
    reg.set_defaults(func=_cmd_data_register)
    ds = data_sub.add_parser("datasheet", help="generate datasheet.md from registry fields")
    ds.add_argument("name", nargs="*", choices=sorted(REGISTRY))
    ds.add_argument("--all", action="store_true", help="write datasheets for every dataset")
    ds.add_argument("--out", default=None, help="output file or directory")
    ds.set_defaults(func=_cmd_data_datasheet)

    splits = sub.add_parser("splits", help="split manifest commands")
    splits_sub = splits.add_subparsers(dest="splits_cmd", required=True)
    mk = splits_sub.add_parser("make", help="write manifest and run leakage assertions")
    mk.add_argument("--config", required=True)
    mk.add_argument("--out", default=None)
    mk.set_defaults(func=_cmd_splits_make)

    runp = sub.add_parser("run", help="train + calibrate + eval (resumable)")
    runp.add_argument("--config", required=True)
    runp.add_argument("--interrupt-at-step", type=int, default=None)
    runp.set_defaults(func=_cmd_run)

    resp = sub.add_parser("resume", help="resume a run after a session kill")
    resp.add_argument("run_id")
    resp.add_argument("--artifact-root", default=None)
    resp.add_argument("--interrupt-at-step", type=int, default=None)
    resp.set_defaults(func=_cmd_resume)

    for name, hlp in (
        ("train", "train stage (alias of run pipeline)"),
        ("eval", "evaluation stage"),
        ("conformal", "conformal calibration stage"),
    ):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("--config", required=True)
        sp.set_defaults(func=_cmd_stage, command=name)

    matrix = sub.add_parser("matrix", help="experiment matrix commands")
    matrix_sub = matrix.add_subparsers(dest="matrix_cmd", required=True)
    plan = matrix_sub.add_parser("plan", help="expand matrix and estimate GPU-hours")
    plan.add_argument("--config", required=True)
    plan.set_defaults(func=_cmd_matrix_plan)

    rep = sub.add_parser("report", help="emit Track A tables + Track B context table")
    rep.add_argument("--runs", nargs="+", required=True)
    rep.add_argument("--artifact-root", default=None)
    rep.add_argument("--out", default=None)
    rep.add_argument("--acknowledge-provisional", action="store_true")
    rep.set_defaults(func=_cmd_report)

    dash = sub.add_parser("dash", help="start Streamlit dashboard")
    dash.set_defaults(func=_cmd_dash)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
