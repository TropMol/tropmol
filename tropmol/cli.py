"""Command-line interface (CLI) for the TropMol v2.0 package."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from tropmol.constants import (
    DEFAULT_CONFIDENCE,
    DEFAULT_CONFORMAL_PROFILE,
    PACKAGE_VERSION,
    SUPPORTED_CONFIDENCES,
)
from tropmol.download import compute_sha256, download_artifact
from tropmol.models import load_module, resolve_artifact_path
from tropmol.registry import get_artifact_spec, list_registered_modules


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser for the ``tropmol`` CLI."""
    parser = argparse.ArgumentParser(
        prog="tropmol",
        description=(
            "TropMol v2.0 — Consensus QSAR prediction (HGB+SVR), "
            "Applicability Domain (AD), and Conformal Uncertainty."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"tropmol {PACKAGE_VERSION}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: predict
    p_pred = subparsers.add_parser(
        "predict",
        help="Run predictions for a single SMILES string or a CSV file.",
    )
    p_pred.add_argument(
        "--module",
        "-m",
        required=True,
        help="Registered QSAR module name (e.g., caipora, boitata).",
    )
    p_pred.add_argument(
        "--model-path",
        default=None,
        help="Explicit path to a local .joblib artifact (optional).",
    )
    p_pred.add_argument(
        "--smiles",
        "-s",
        default=None,
        help="Single SMILES string for direct prediction.",
    )
    p_pred.add_argument(
        "--input",
        "-i",
        dest="input_csv",
        default=None,
        help="Input CSV file containing a SMILES column.",
    )
    p_pred.add_argument(
        "--smiles-col",
        default="smiles",
        help="Name of the SMILES column in the input CSV (default: smiles).",
    )
    p_pred.add_argument(
        "--output",
        "-o",
        dest="output_csv",
        default=None,
        help="Output CSV path for batch predictions.",
    )
    p_pred.add_argument(
        "--confidence",
        choices=SUPPORTED_CONFIDENCES,
        default=DEFAULT_CONFIDENCE,
        help=f"Conformal coverage level (default: {DEFAULT_CONFIDENCE}).",
    )
    p_pred.add_argument(
        "--profile",
        default=DEFAULT_CONFORMAL_PROFILE,
        help=f"Conformal calibration profile (default: {DEFAULT_CONFORMAL_PROFILE}).",
    )
    p_pred.add_argument(
        "--no-download",
        action="store_true",
        help="Disable automatic download if the artifact is not found locally.",
    )
    p_pred.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print a single prediction result in JSON format.",
    )

    # Subcommand: info
    p_info = subparsers.add_parser(
        "info",
        help="Display metadata for the loaded .joblib artifact.",
    )
    p_info.add_argument(
        "--module",
        "-m",
        required=True,
        help="QSAR module to inspect.",
    )
    p_info.add_argument(
        "--model-path",
        default=None,
        help="Explicit path to a local .joblib artifact (optional).",
    )
    p_info.add_argument(
        "--no-download",
        action="store_true",
        help="Disable automatic download if the artifact is not found locally.",
    )

    # Subcommand: download
    p_dl = subparsers.add_parser(
        "download",
        help="Download official .joblib artifacts (GitHub Releases -> Zenodo) to the local cache.",
    )
    p_dl.add_argument(
        "--module",
        "-m",
        default="all",
        help="Module to download (e.g., caipora, boitata, or all).",
    )
    p_dl.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if the file already exists in cache.",
    )

    # Subcommand: list
    subparsers.add_parser(
        "list",
        help="List registered modules and their local cache availability.",
    )

    # Subcommand: sha256
    p_sha = subparsers.add_parser(
        "sha256",
        help="Compute the SHA-256 checksum of a file for release verification.",
    )
    p_sha.add_argument(
        "file_path",
        help="Path to the file to hash.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Main entry point for the ``tropmol`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        rows = []
        for mod_name in list_registered_modules():
            spec = get_artifact_spec(mod_name)
            try:
                local_path = str(resolve_artifact_path(mod_name, auto_download=False))
            except FileNotFoundError:
                local_path = None
            rows.append(
                {
                    "module": spec.module,
                    "version": spec.version,
                    "filename": spec.filename,
                    "local_path": local_path,
                    "mirrors_configured": len(spec.mirror_urls()),
                    "description": spec.description,
                }
            )
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0

    if args.command == "sha256":
        digest = compute_sha256(args.file_path)
        print(f"{digest}  {args.file_path}")
        return 0

    if args.command == "download":
        targets = (
            list_registered_modules()
            if args.module.strip().lower() == "all"
            else (args.module.strip().lower(),)
        )
        for mod_name in targets:
            path = download_artifact(mod_name, force=args.force)
            print(f"{mod_name}: {path}")
        return 0

    if args.command == "info":
        model = load_module(
            args.module,
            model_path=args.model_path,
            auto_download=not args.no_download,
        )
        print(json.dumps(model.info(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "predict":
        if not args.smiles and not args.input_csv:
            parser.error("Provide either --smiles or --input to run predictions.")

        model = load_module(
            args.module,
            model_path=args.model_path,
            confidence=args.confidence,
            conformal_profile=args.profile,
            auto_download=not args.no_download,
        )

        if args.smiles:
            res = model.predict(args.smiles)
            if args.as_json:
                print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(model.format_report(res))
            return 0 if res.is_valid else 2

        df_out = model.predict_csv(
            args.input_csv,
            smiles_col=args.smiles_col,
            output_csv=args.output_csv,
        )
        if args.output_csv:
            print(f"Predictions saved to: {args.output_csv} ({len(df_out)} rows)")
        else:
            print(df_out.to_string(index=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
