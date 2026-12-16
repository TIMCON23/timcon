from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from data_pipeline.exporters import export_bundle
from data_pipeline.registry import available_adapters, get_adapter
from data_pipeline.validation import validate_bundle


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return value


def command_list(_: argparse.Namespace) -> int:
    print("\n".join(available_adapters()))
    return 0


def command_inspect(args: argparse.Namespace) -> int:
    config = load_config(args.config) if args.config else {}
    adapter = get_adapter(args.dataset)
    print(json.dumps(adapter.inspect(Path(args.source), config), indent=2, ensure_ascii=False))
    return 0


def command_import(args: argparse.Namespace) -> int:
    config = load_config(args.config) if args.config else {}
    adapter = get_adapter(args.dataset)
    raw = adapter.load(Path(args.source), config)
    bundle = adapter.normalize(raw, config)
    report = adapter.validate(bundle, config)
    bundle.quality_report = type(bundle.quality_report).from_dict(report) if False else bundle.quality_report
    from data_pipeline.contracts import QualityReport

    bundle.quality_report = QualityReport(
        row_count=report["row_count"],
        missing_fraction=report["missing_fraction"],
        duplicate_rows=report["duplicate_rows"],
        duplicate_timestamps=report["duplicate_timestamps"],
        monotonic_timestamp=report["monotonic_timestamp"],
        interval_statistics=report["interval_statistics"],
        errors=report["errors"],
        warnings=report["warnings"],
    )
    if report["errors"]:
        print(json.dumps(report, indent=2, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(export_bundle(bundle, Path(args.out)), indent=2, ensure_ascii=False))
    return 0


def command_validate(args: argparse.Namespace) -> int:
    import pandas as pd

    path = Path(args.path)
    observations_path = path / "observations.parquet"
    if not observations_path.exists():
        print(f"Missing canonical observations: {observations_path}", file=sys.stderr)
        return 2
    observations = pd.read_parquet(observations_path)
    required = {"dataset_id", "instance_id", "entity_id", "source_kind", "sample_index"}
    missing = sorted(required.difference(observations.columns))
    if missing:
        print(
            "Missing required canonical metadata: " + ", ".join(missing),
            file=sys.stderr,
        )
        return 2
    print(json.dumps({"valid": True, "row_count": len(observations)}, ensure_ascii=False))
    return 0


def command_prepare(args: argparse.Namespace) -> int:
    experiment = load_config(Path(args.config))
    dataset = experiment["dataset"]
    dataset_id = dataset["id"]
    source_dir = Path(dataset["source_dir"])
    if not source_dir.exists():
        raise FileNotFoundError(f"Dataset source directory not found: {source_dir}")

    adapter = get_adapter(dataset_id)
    raw = adapter.load(source_dir, dataset)
    bundle = adapter.normalize(raw, dataset)
    report = adapter.validate(bundle, dataset)
    if report["errors"]:
        print(json.dumps(report, indent=2, ensure_ascii=False), file=sys.stderr)
        return 2

    out = Path(args.out) if args.out else Path("data/processed") / dataset_id
    export_bundle(bundle, out)
    print(json.dumps({"prepared": str(out), "row_count": len(bundle.observations)}, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m data_pipeline.cli")
    subcommands = parser.add_subparsers(dest="command", required=True)

    list_parser = subcommands.add_parser("list")
    list_parser.set_defaults(handler=command_list)

    inspect_parser = subcommands.add_parser("inspect")
    inspect_parser.add_argument("--dataset", required=True)
    inspect_parser.add_argument("--source", required=True)
    inspect_parser.add_argument("--config")
    inspect_parser.set_defaults(handler=command_inspect)

    import_parser = subcommands.add_parser("import")
    import_parser.add_argument("--dataset", required=True)
    import_parser.add_argument("--source", required=True)
    import_parser.add_argument("--out", required=True)
    import_parser.add_argument("--config")
    import_parser.set_defaults(handler=command_import)

    validate_parser = subcommands.add_parser("validate")
    validate_parser.add_argument("--dataset", required=True)
    validate_parser.add_argument("--path", required=True)
    validate_parser.set_defaults(handler=command_validate)

    prepare_parser = subcommands.add_parser("prepare")
    prepare_parser.add_argument("--dataset", required=True)
    prepare_parser.add_argument("--config", required=True)
    prepare_parser.add_argument("--out")
    prepare_parser.set_defaults(handler=command_prepare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
