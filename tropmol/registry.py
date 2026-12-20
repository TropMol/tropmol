"""Central extensible registry for TropMol modules and download mirrors (GitHub + Zenodo)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Final

# ==============================================================================
# DISTRIBUTION CONFIGURATION — TROPMOL v2.0
# ==============================================================================
DEFAULT_GITHUB_REPO: Final[str] = os.environ.get(
    "TROPMOL_GITHUB_REPO",
    "TropMol/tropmol",
)
# Points to the release hosting the immutable v2.0.0 .joblib production artifacts.
DEFAULT_RELEASE_TAG: Final[str] = "v2.0.0"

# Replace "ZENODO_RECORD_ID" with the numeric Zenodo record ID (e.g., "12345678")
# once the Zenodo deposit is published to enable the fallback mirror.
DEFAULT_ZENODO_RECORD_ID: Final[str] = os.environ.get(
    "TROPMOL_ZENODO_RECORD_ID",
    "ZENODO_RECORD_ID",
)

# Official SHA-256 digests of the Stage 6 production artifacts
DEFAULT_SHA256: Final[dict[str, str | None]] = {
    "caipora": "10edb8fa053bbeeab37a17d0b1b57365d238fcfebd21fecc2555e15f921dac7b",
    "boitata": "973b62e32d2c2fb4178a9885d1de3e7ba77e9b644dacbd1da63093b7fd6ffc31",
}

_PLACEHOLDER_MARKERS: Final[tuple[str, ...]] = (
    "YOUR_USER",
    "SEU_USUARIO",
    "ZENODO_RECORD_ID",
)


@dataclass(frozen=True)
class ArtifactSpec:
    """Distribution and integrity metadata for a module's ``.joblib`` artifact."""

    module: str
    filename: str
    version: str
    github_url: str | None = None
    zenodo_url: str | None = None
    sha256: str | None = None
    description: str = ""
    display_label: str | None = None

    def mirror_urls(self) -> tuple[tuple[str, str], ...]:
        """Returns configured mirrors in priority order (GitHub Releases -> Zenodo)."""
        candidates: list[tuple[str, str]] = []
        for source_name, url in (
            ("GitHub Releases", self.github_url),
            ("Zenodo", self.zenodo_url),
        ):
            if url and not any(marker in url for marker in _PLACEHOLDER_MARKERS):
                candidates.append((source_name, url))
        return tuple(candidates)


def build_github_release_url(
    filename: str,
    *,
    repo: str = DEFAULT_GITHUB_REPO,
    tag: str = DEFAULT_RELEASE_TAG,
) -> str:
    """Builds the direct download URL for a GitHub Releases asset."""
    return f"https://github.com/{repo}/releases/download/{tag}/{filename}"


def build_zenodo_file_url(
    filename: str,
    *,
    record_id: str = DEFAULT_ZENODO_RECORD_ID,
) -> str:
    """Builds the direct download URL for a file hosted on Zenodo."""
    return f"https://zenodo.org/records/{record_id}/files/{filename}?download=1"


# Official module registry for TropMol v2.0.
# To add a new module in future releases (e.g., v2.1.0), append an entry to
# ARTIFACT_REGISTRY or call register_artifact() at runtime.
ARTIFACT_REGISTRY: dict[str, ArtifactSpec] = {
    "caipora": ArtifactSpec(
        module="caipora",
        filename="caipora_v2.joblib",
        version="2.0.0",
        github_url=build_github_release_url("caipora_v2.joblib"),
        zenodo_url=build_zenodo_file_url("caipora_v2.joblib"),
        sha256=DEFAULT_SHA256["caipora"],
        description="Cruzain inhibitors (Trypanosoma cruzi).",
        display_label="TropMol-Caipora",
    ),
    "boitata": ArtifactSpec(
        module="boitata",
        filename="boitata_v2.joblib",
        version="2.0.0",
        github_url=build_github_release_url("boitata_v2.joblib"),
        zenodo_url=build_zenodo_file_url("boitata_v2.joblib"),
        sha256=DEFAULT_SHA256["boitata"],
        description="Acetylcholinesterase (AChE) inhibitors.",
        display_label="TropMol-Boitatá",
    ),
}


def list_registered_modules() -> tuple[str, ...]:
    """Returns the names of all modules currently registered in TropMol."""
    return tuple(ARTIFACT_REGISTRY.keys())


def get_artifact_spec(module_name: str) -> ArtifactSpec:
    """Retrieves the artifact specification for the requested module."""
    key = module_name.strip().lower()
    if key not in ARTIFACT_REGISTRY:
        available = list_registered_modules()
        raise ValueError(
            f"Unknown module: '{module_name}'. "
            f"Registered modules: {available}."
        )
    return ARTIFACT_REGISTRY[key]


def register_artifact(spec: ArtifactSpec, *, overwrite: bool = False) -> None:
    """Registers a new module (or updates an existing one) in the global registry.

    Enables extending the library with new QSAR models without modifying core code.
    """
    key = spec.module.strip().lower()
    if not key:
        raise ValueError("Module name in ArtifactSpec cannot be empty.")
    if key in ARTIFACT_REGISTRY and not overwrite:
        raise ValueError(
            f"Module '{key}' is already registered. Use overwrite=True to replace it."
        )
    ARTIFACT_REGISTRY[key] = spec
