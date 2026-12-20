"""Registro central e extensível de módulos e espelhos (GitHub Releases + Zenodo)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Final

# ==============================================================================
# CONFIGURAÇÃO DE PUBLICAÇÃO — TROPMOL v2.0.0
# ==============================================================================
DEFAULT_GITHUB_REPO: Final[str] = os.environ.get(
    "TROPMOL_GITHUB_REPO",
    "TropMol/tropmol",
)
DEFAULT_RELEASE_TAG: Final[str] = "v2.0.0"

# Substitua "ZENODO_RECORD_ID" pelo número final do DOI reservado no Zenodo
# (ex.: "12345678") antes de publicar a versão final com espelho Zenodo ativo.
DEFAULT_ZENODO_RECORD_ID: Final[str] = os.environ.get(
    "TROPMOL_ZENODO_RECORD_ID",
    "ZENODO_RECORD_ID",
)

# Hashes SHA-256 oficiais dos artefatos de produção gerados na Etapa 6 (Parte 1)
DEFAULT_SHA256: Final[dict[str, str | None]] = {
    "caipora": "10edb8fa053bbeeab37a17d0b1b57365d238fcfebd21fecc2555e15f921dac7b",
    "boitata": "973b62e32d2c2fb4178a9885d1de3e7ba77e9b644dacbd1da63093b7fd6ffc31",
}

_PLACEHOLDER_MARKERS: Final[tuple[str, ...]] = (
    "SEU_USUARIO",
    "ZENODO_RECORD_ID",
)


@dataclass(frozen=True)
class ArtifactSpec:
    """Metadados de distribuição e integridade para o artefato ``.joblib`` de um módulo."""

    module: str
    filename: str
    version: str
    github_url: str | None = None
    zenodo_url: str | None = None
    sha256: str | None = None
    description: str = ""

    def mirror_urls(self) -> tuple[tuple[str, str], ...]:
        """Retorna os espelhos configurados em ordem de prioridade (GitHub -> Zenodo)."""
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
    """Monta a URL direta de download de um asset em GitHub Releases."""
    return f"https://github.com/{repo}/releases/download/{tag}/{filename}"


def build_zenodo_file_url(
    filename: str,
    *,
    record_id: str = DEFAULT_ZENODO_RECORD_ID,
) -> str:
    """Monta a URL direta de download de um arquivo hospedado no Zenodo."""
    return f"https://zenodo.org/records/{record_id}/files/{filename}?download=1"


# Registro oficial de módulos da distribuição TropMol v2.0.
# Para adicionar um novo módulo em versões futuras (ex.: v2.1.0), basta incluir
# uma nova entrada em ARTIFACT_REGISTRY ou usar register_artifact() em tempo de execução.
ARTIFACT_REGISTRY: dict[str, ArtifactSpec] = {
    "caipora": ArtifactSpec(
        module="caipora",
        filename="caipora_v2.joblib",
        version="2.0.0",
        github_url=build_github_release_url("caipora_v2.joblib"),
        zenodo_url=build_zenodo_file_url("caipora_v2.joblib"),
        sha256=DEFAULT_SHA256["caipora"],
        description="Inibidores de cruzaína (Trypanosoma cruzi).",
    ),
    "boitata": ArtifactSpec(
        module="boitata",
        filename="boitata_v2.joblib",
        version="2.0.0",
        github_url=build_github_release_url("boitata_v2.joblib"),
        zenodo_url=build_zenodo_file_url("boitata_v2.joblib"),
        sha256=DEFAULT_SHA256["boitata"],
        description="Inibidores de acetilcolinesterase (AChE).",
    ),
}


def list_registered_modules() -> tuple[str, ...]:
    """Retorna os nomes de todos os módulos atualmente registrados no TropMol."""
    return tuple(ARTIFACT_REGISTRY.keys())


def get_artifact_spec(module_name: str) -> ArtifactSpec:
    """Recupera a especificação de artefato do módulo informado."""
    key = module_name.strip().lower()
    if key not in ARTIFACT_REGISTRY:
        available = list_registered_modules()
        raise ValueError(
            f"Módulo desconhecido: '{module_name}'. "
            f"Módulos registrados: {available}."
        )
    return ARTIFACT_REGISTRY[key]


def register_artifact(spec: ArtifactSpec, *, overwrite: bool = False) -> None:
    """Registra um novo módulo (ou atualiza um existente) no registro global.

    Permite estender a biblioteca com novos modelos QSAR sem alterar o código-núcleo.
    """
    key = spec.module.strip().lower()
    if not key:
        raise ValueError("O nome do módulo em ArtifactSpec não pode ser vazio.")
    if key in ARTIFACT_REGISTRY and not overwrite:
        raise ValueError(
            f"O módulo '{key}' já está registrado. Use overwrite=True para substituí-lo."
        )
    ARTIFACT_REGISTRY[key] = spec
