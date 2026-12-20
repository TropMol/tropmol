"""TropMol v2.0 — Pacote QSAR de consenso para Cruzaína (Caipora) e AChE (Boitatá)."""

from __future__ import annotations

from tropmol.ad import ADAssessment, ApplicabilityDomain
from tropmol.constants import PACKAGE_VERSION as __version__
from tropmol.download import compute_sha256, download_artifact, verify_sha256
from tropmol.explain import ShapExplanation
from tropmol.models import BaseQSARModel, Boitata, Caipora, PredictionResult, load_module
from tropmol.registry import (
    ARTIFACT_REGISTRY,
    ArtifactSpec,
    get_artifact_spec,
    list_registered_modules,
    register_artifact,
)
from tropmol.standardizer import StandardizationResult, standardize_smiles

__all__ = [
    "__version__",
    "ADAssessment",
    "ARTIFACT_REGISTRY",
    "ApplicabilityDomain",
    "ArtifactSpec",
    "BaseQSARModel",
    "Boitata",
    "Caipora",
    "PredictionResult",
    "ShapExplanation",
    "StandardizationResult",
    "compute_sha256",
    "download_artifact",
    "get_artifact_spec",
    "list_registered_modules",
    "load_module",
    "register_artifact",
    "standardize_smiles",
    "verify_sha256",
]
