"""High-level public classes for the TropMol v2.0 package (Caipora and Boitatá)."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

from tropmol.ad import ApplicabilityDomain
from tropmol.constants import (
    DEFAULT_CACHE_MODELS_DIR,
    DEFAULT_CONFIDENCE,
    DEFAULT_CONFORMAL_PROFILE,
    DEFAULT_DRIVE_MODELS_DIR,
    DEFAULT_LOCAL_MODELS_DIR,
    ENV_MODELS_DIR,
    EXPECTED_SCHEMA_VERSION,
)
from tropmol.download import download_artifact
from tropmol.explain import ShapExplanation, explain_single_hgb
from tropmol.featurizer import HybridFeaturizer
from tropmol.inference import (
    compute_conformal_half_widths,
    pic50_to_ic50_nm,
    pic50_to_ic50_um,
    predict_consensus,
)
from tropmol.registry import ARTIFACT_REGISTRY, get_artifact_spec
from tropmol.standardizer import StandardizationResult, standardize_smiles


@dataclass(frozen=True)
class PredictionResult:
    """Complete inference result for a single molecule in TropMol v2.0."""

    module: str
    input_smiles: str
    canonical_smiles: str | None
    is_valid: bool
    pIC50: float | None
    pIC50_hgb: float | None
    pIC50_svr: float | None
    ic50_uM: float | None
    ic50_nM: float | None
    disagreement_hgb_svr: float | None
    confidence_level: str
    conformal_profile: str
    conformal_half_width: float | None
    interval_low: float | None
    interval_high: float | None
    max_tanimoto: float | None
    ad_status: str | None
    inside_ad: bool | None
    nearest_smiles: str | None
    nearest_pIC50: float | None
    exotic_elements: tuple[str, ...]
    warnings: tuple[str, ...]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Converts the result to a flat dictionary ready for tabular or JSON serialization."""
        data = asdict(self)
        data["exotic_elements"] = ", ".join(self.exotic_elements)
        data["warnings"] = " | ".join(self.warnings)
        return data


def resolve_artifact_path(
    module_name: str,
    model_path: str | os.PathLike[str] | None = None,
    *,
    auto_download: bool = True,
    force_download: bool = False,
) -> Path:
    """Locates a ``.joblib`` artifact locally or downloads it automatically from mirrors."""
    if model_path is not None:
        explicit = Path(model_path).expanduser()
        if not explicit.is_file():
            raise FileNotFoundError(
                f"Specified artifact file not found: '{explicit}'."
            )
        return explicit

    spec = get_artifact_spec(module_name)
    filename = spec.filename

    if not force_download:
        search_dirs: list[Path] = []

        env_dir = os.environ.get(ENV_MODELS_DIR)
        if env_dir:
            search_dirs.append(Path(env_dir).expanduser())

        search_dirs.extend(
            [
                Path.cwd(),
                DEFAULT_LOCAL_MODELS_DIR,
                DEFAULT_DRIVE_MODELS_DIR,
                DEFAULT_CACHE_MODELS_DIR,
            ]
        )

        for directory in search_dirs:
            candidate = directory / filename
            if candidate.is_file():
                return candidate
    else:
        search_dirs = [DEFAULT_CACHE_MODELS_DIR]

    if auto_download and spec.mirror_urls():
        return download_artifact(spec.module, force=force_download)

    searched = "\n  - ".join(str(d / filename) for d in search_dirs)
    raise FileNotFoundError(
        f"Artifact '{filename}' not found in default directories:\n  - {searched}\n"
        f"Provide the path via model_path='...', set the {ENV_MODELS_DIR} "
        f"environment variable, or configure public mirrors in tropmol/registry.py."
    )


class BaseQSARModel:
    """Extensible base class for any QSAR module in the TropMol v2.0 ecosystem."""

    MODULE_NAME: str = ""

    def __init__(
        self,
        model_path: str | os.PathLike[str] | None = None,
        *,
        module_name: str | None = None,
        conformal_profile: str = DEFAULT_CONFORMAL_PROFILE,
        confidence: str = DEFAULT_CONFIDENCE,
        auto_download: bool = True,
        force_download: bool = False,
    ) -> None:
        resolved_module = (module_name or self.MODULE_NAME).strip().lower()
        if not resolved_module:
            raise ValueError(
                "Define MODULE_NAME on the subclass or pass module_name explicitly."
            )

        self._expected_module = resolved_module
        self.artifact_path: Path = resolve_artifact_path(
            resolved_module,
            model_path,
            auto_download=auto_download,
            force_download=force_download,
        )
        self._artifact: dict[str, Any] = joblib.load(self.artifact_path)
        self._validate_artifact()

        self.module: str = str(self._artifact["module"])
        spec = ARTIFACT_REGISTRY.get(self.module.strip().lower())
        if spec is not None and spec.display_label:
            self.label: str = spec.display_label
        else:
            self.label = str(self._artifact["label"])
        self.target_name: str = str(self._artifact["target_name"])
        self.conformal_profile: str = conformal_profile
        self.confidence: str = confidence

        self._featurizer = HybridFeaturizer(self._artifact["feature_spec"])
        self._ad = ApplicabilityDomain(
            self._artifact["applicability_domain"],
            module_label=self.label,
        )

    def _validate_artifact(self) -> None:
        """Verifies minimal schema integrity of the loaded artifact."""
        required_keys = {
            "schema_version",
            "module",
            "label",
            "target_name",
            "feature_spec",
            "models",
            "applicability_domain",
            "conformal",
        }
        missing = required_keys - set(self._artifact.keys())
        if missing:
            raise ValueError(
                f"Incompatible artifact '{self.artifact_path}'; "
                f"missing keys: {sorted(missing)}."
            )

        schema_ver = str(self._artifact["schema_version"])
        if schema_ver != EXPECTED_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible schema version ({schema_ver}); "
                f"expected {EXPECTED_SCHEMA_VERSION}."
            )

        artifact_mod = str(self._artifact["module"]).strip().lower()
        if self._expected_module and artifact_mod != self._expected_module:
            raise ValueError(
                f"Artifact belongs to module '{artifact_mod}', "
                f"but was loaded for '{self._expected_module}'."
            )

    def info(self) -> dict[str, Any]:
        """Returns training, conformal calibration, and Stage 5 validation metadata."""
        return {
            "module": self.module,
            "label": self.label,
            "target_name": self.target_name,
            "schema_version": self._artifact["schema_version"],
            "created_utc": self._artifact.get("created_utc"),
            "artifact_path": str(self.artifact_path),
            "training_summary": self._artifact.get("training_summary", {}),
            "conformal_profiles": list(self._artifact["conformal"]["profiles"].keys()),
            "stage5_validation_reference": self._artifact.get(
                "stage5_validation_reference", {}
            ),
        }

    def predict(
        self,
        smiles: str,
        *,
        confidence: str | None = None,
        conformal_profile: str | None = None,
    ) -> PredictionResult:
        """Predicts ``pIC50``, ``IC50``, conformal uncertainty, and AD for a single SMILES."""
        results = self._predict_many(
            [smiles],
            confidence=confidence or self.confidence,
            conformal_profile=conformal_profile or self.conformal_profile,
        )
        return results[0]

    def predict_batch(
        self,
        smiles_list: Sequence[str],
        *,
        confidence: str | None = None,
        conformal_profile: str | None = None,
    ) -> pd.DataFrame:
        """Runs batch predictions and returns a consolidated ``pandas.DataFrame``."""
        conf_lvl = confidence or self.confidence
        prof = conformal_profile or self.conformal_profile
        results = self._predict_many(
            smiles_list,
            confidence=conf_lvl,
            conformal_profile=prof,
        )
        return pd.DataFrame([res.to_dict() for res in results])

    def predict_csv(
        self,
        input_csv: str | os.PathLike[str],
        *,
        smiles_col: str = "smiles",
        output_csv: str | os.PathLike[str] | None = None,
        confidence: str | None = None,
        conformal_profile: str | None = None,
    ) -> pd.DataFrame:
        """Reads SMILES from a CSV file, runs batch inference, and optionally writes output."""
        df_in = pd.read_csv(input_csv)
        if smiles_col not in df_in.columns:
            raise KeyError(
                f"Column '{smiles_col}' not found in '{input_csv}'. "
                f"Available columns: {df_in.columns.tolist()}."
            )

        df_pred = self.predict_batch(
            df_in[smiles_col].astype(str).tolist(),
            confidence=confidence,
            conformal_profile=conformal_profile,
        )
        df_out = pd.concat([df_in.reset_index(drop=True), df_pred], axis=1)

        if output_csv is not None:
            df_out.to_csv(output_csv, index=False)

        return df_out

    def explain(self, smiles: str, *, top_k: int = 8) -> ShapExplanation:
        """Computes local SHAP explanation (via the HGB component) for a single molecule."""
        std = standardize_smiles(smiles)
        if not std.is_valid or std.mol is None:
            raise ValueError(std.error or f"Invalid SMILES: '{smiles}'.")

        x_hybrid, _ = self._featurizer.transform_mols([std.mol])
        return explain_single_hgb(
            self._artifact["models"]["hgb"],
            x_hybrid[0],
            self._featurizer.feature_names,
            self._featurizer.block_slices,
            top_k=top_k,
        )

    def format_report(self, result: PredictionResult) -> str:
        """Formats a human-readable prediction report for terminal or notebook output."""
        if not result.is_valid or result.pIC50 is None:
            return (
                f"[{self.label}] Prediction error\n"
                f"  Input SMILES : {result.input_smiles}\n"
                f"  Reason       : {result.error}"
            )

        lines = [
            f"=== {self.label} — {self.target_name} ===",
            f"  Canonical SMILES (2D) : {result.canonical_smiles}",
            (
                f"  Predicted pIC50       : {result.pIC50:.2f} "
                f"(± {result.conformal_half_width:.2f}, {result.confidence_level} CI: "
                f"[{result.interval_low:.2f}, {result.interval_high:.2f}])"
            ),
            (
                f"  Estimated IC50        : {result.ic50_uM:.4f} uM "
                f"({result.ic50_nM:.2f} nM)"
            ),
            (
                f"  Consensus (HGB / SVR) : {result.pIC50_hgb:.2f} / {result.pIC50_svr:.2f} "
                f"(|delta| = {result.disagreement_hgb_svr:.3f})"
            ),
            (
                f"  Domain (AD)           : {result.ad_status} "
                f"(Max Tanimoto = {result.max_tanimoto:.3f})"
            ),
            (
                f"  Nearest analog        : exp. pIC50 = {result.nearest_pIC50:.2f} | "
                f"{result.nearest_smiles}"
            ),
        ]

        if result.exotic_elements:
            lines.append(
                f"  Exotic elements       : {', '.join(result.exotic_elements)}"
            )

        for warning_msg in result.warnings:
            lines.append(f"  * {warning_msg}")

        return "\n".join(lines)

    def _predict_many(
        self,
        smiles_list: Sequence[str],
        *,
        confidence: str,
        conformal_profile: str,
    ) -> list[PredictionResult]:
        """Internal vectorized pipeline: standardization -> features -> consensus -> AD -> conformal."""
        std_results: list[StandardizationResult] = [
            standardize_smiles(smi) for smi in smiles_list
        ]

        valid_positions = [i for i, sr in enumerate(std_results) if sr.is_valid and sr.mol]
        valid_mols = [std_results[i].mol for i in valid_positions if std_results[i].mol]

        output: list[PredictionResult | None] = [None] * len(std_results)

        for idx, sr in enumerate(std_results):
            if not sr.is_valid:
                output[idx] = PredictionResult(
                    module=self.module,
                    input_smiles=sr.input_smiles,
                    canonical_smiles=None,
                    is_valid=False,
                    pIC50=None,
                    pIC50_hgb=None,
                    pIC50_svr=None,
                    ic50_uM=None,
                    ic50_nM=None,
                    disagreement_hgb_svr=None,
                    confidence_level=confidence,
                    conformal_profile=conformal_profile,
                    conformal_half_width=None,
                    interval_low=None,
                    interval_high=None,
                    max_tanimoto=None,
                    ad_status=None,
                    inside_ad=None,
                    nearest_smiles=None,
                    nearest_pIC50=None,
                    exotic_elements=(),
                    warnings=sr.warnings,
                    error=sr.error,
                )

        if valid_mols:
            x_hybrid, x_ecfp4 = self._featurizer.transform_mols(valid_mols)
            pred_cons, pred_hgb, pred_svr = predict_consensus(
                self._artifact["models"],
                x_hybrid,
            )
            ad_assessments = self._ad.evaluate_batch(x_ecfp4)
            max_sims = np.array([a.max_tanimoto for a in ad_assessments], dtype=np.float64)
            disagreement = np.abs(pred_hgb - pred_svr)

            _, half_widths = compute_conformal_half_widths(
                self._artifact["conformal"],
                disagreement,
                max_sims,
                profile=conformal_profile,
                confidence=confidence,
            )

            for local_i, orig_idx in enumerate(valid_positions):
                sr = std_results[orig_idx]
                ad_res = ad_assessments[local_i]
                p_val = float(pred_cons[local_i])
                hw_val = float(half_widths[local_i])

                all_warnings = list(sr.warnings)
                if ad_res.warning is not None:
                    all_warnings.append(ad_res.warning)

                output[orig_idx] = PredictionResult(
                    module=self.module,
                    input_smiles=sr.input_smiles,
                    canonical_smiles=sr.canonical_smiles,
                    is_valid=True,
                    pIC50=round(p_val, 4),
                    pIC50_hgb=round(float(pred_hgb[local_i]), 4),
                    pIC50_svr=round(float(pred_svr[local_i]), 4),
                    ic50_uM=round(pic50_to_ic50_um(p_val), 6),
                    ic50_nM=round(pic50_to_ic50_nm(p_val), 3),
                    disagreement_hgb_svr=round(float(disagreement[local_i]), 4),
                    confidence_level=confidence,
                    conformal_profile=conformal_profile,
                    conformal_half_width=round(hw_val, 4),
                    interval_low=round(p_val - hw_val, 4),
                    interval_high=round(p_val + hw_val, 4),
                    max_tanimoto=round(ad_res.max_tanimoto, 4),
                    ad_status=ad_res.status,
                    inside_ad=ad_res.inside_ad,
                    nearest_smiles=ad_res.nearest_smiles,
                    nearest_pIC50=round(ad_res.nearest_pIC50, 4),
                    exotic_elements=sr.exotic_elements,
                    warnings=tuple(all_warnings),
                    error=None,
                )

        return [item for item in output if item is not None]


class Caipora(BaseQSARModel):
    """TropMol-Caipora v2.0 module for predicting *T. cruzi* cruzain inhibitors."""

    MODULE_NAME: str = "caipora"


class Boitata(BaseQSARModel):
    """TropMol-Boitatá v2.0 module for predicting AChE inhibitors."""

    MODULE_NAME: str = "boitata"


def load_module(
    module_name: str,
    model_path: str | os.PathLike[str] | None = None,
    *,
    conformal_profile: str = DEFAULT_CONFORMAL_PROFILE,
    confidence: str = DEFAULT_CONFIDENCE,
    auto_download: bool = True,
    force_download: bool = False,
) -> BaseQSARModel:
    """Dynamically loads any registered module (official or custom-registered)."""
    key = module_name.strip().lower()
    if key == "caipora":
        return Caipora(
            model_path=model_path,
            conformal_profile=conformal_profile,
            confidence=confidence,
            auto_download=auto_download,
            force_download=force_download,
        )
    if key == "boitata":
        return Boitata(
            model_path=model_path,
            conformal_profile=conformal_profile,
            confidence=confidence,
            auto_download=auto_download,
            force_download=force_download,
        )
    return BaseQSARModel(
        model_path=model_path,
        module_name=key,
        conformal_profile=conformal_profile,
        confidence=confidence,
        auto_download=auto_download,
        force_download=force_download,
    )
