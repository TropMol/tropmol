"""Download automático e verificação SHA-256 dos artefatos ``.joblib``."""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Final

from tropmol.constants import DEFAULT_CACHE_MODELS_DIR, PACKAGE_VERSION
from tropmol.registry import ArtifactSpec, get_artifact_spec

_CHUNK_SIZE: Final[int] = 1024 * 1024  # 1 MiB
_USER_AGENT: Final[str] = f"tropmol/{PACKAGE_VERSION} (+https://github.com/TropMol/tropmol)"


def compute_sha256(file_path: str | os.PathLike[str]) -> str:
    """Calcula o digest hexadecimal SHA-256 de um arquivo em disco."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_sha256(file_path: str | os.PathLike[str], expected_sha256: str) -> bool:
    """Compara o SHA-256 calculado de ``file_path`` com o hash esperado."""
    actual = compute_sha256(file_path).lower()
    return actual == expected_sha256.strip().lower()


def _download_from_url(
    url: str,
    dest_path: Path,
    *,
    timeout: float,
    quiet: bool,
) -> None:
    """Baixa uma URL para um arquivo temporário ``.part`` e o move atomicamente."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f"{dest_path.name}.part")

    request = urllib.request.Request(
        url,
        headers={"User-Agent": _USER_AGENT},
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            total_header = response.headers.get("Content-Length")
            total_bytes = int(total_header) if total_header and total_header.isdigit() else 0
            downloaded = 0

            with tmp_path.open("wb") as out_file:
                while True:
                    chunk = response.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    downloaded += len(chunk)

                    if not quiet and total_bytes > 0:
                        pct = downloaded / total_bytes * 100.0
                        mb_done = downloaded / (1024 ** 2)
                        mb_tot = total_bytes / (1024 ** 2)
                        print(
                            f"\r  Baixando {dest_path.name}: "
                            f"{mb_done:.1f}/{mb_tot:.1f} MB ({pct:5.1f}%)",
                            end="",
                            file=sys.stderr,
                            flush=True,
                        )

        if not quiet and total_bytes > 0:
            print("", file=sys.stderr)

        os.replace(tmp_path, dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def download_artifact(
    module_name: str,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    force: bool = False,
    verify_checksum: bool = True,
    timeout: float = 60.0,
    quiet: bool = False,
) -> Path:
    """Baixa o artefato ``.joblib`` de um módulo com fallback GitHub Releases -> Zenodo.

    Args:
        module_name: Nome do módulo registrado (ex.: ``"caipora"``, ``"boitata"``).
        cache_dir: Diretório local de cache (padrão: ``~/.cache/tropmol/v2.0``).
        force: Se True, força novo download mesmo que o arquivo já exista em cache.
        verify_checksum: Se True e ``spec.sha256`` estiver definido, valida SHA-256.
        timeout: Tempo máximo (segundos) por tentativa HTTP.
        quiet: Se True, suprime mensagens de progresso no ``stderr``.

    Returns:
        ``Path`` absoluto do arquivo ``.joblib`` baixado e validado em cache.
    """
    spec: ArtifactSpec = get_artifact_spec(module_name)
    target_dir = (
        Path(cache_dir).expanduser()
        if cache_dir is not None
        else DEFAULT_CACHE_MODELS_DIR
    )
    target_path = target_dir / spec.filename

    if target_path.is_file() and not force:
        if not verify_checksum or not spec.sha256 or verify_sha256(target_path, spec.sha256):
            return target_path
        if not quiet:
            print(
                f"[TropMol] Checksum divergente no cache local '{target_path}'. "
                "Refazendo download...",
                file=sys.stderr,
            )

    mirrors = spec.mirror_urls()
    if not mirrors:
        raise RuntimeError(
            f"Nenhuma URL pública configurada para o módulo '{spec.module}'. "
            "Configure DEFAULT_GITHUB_REPO / DEFAULT_ZENODO_RECORD_ID em "
            "tropmol/registry.py, informe model_path='...', ou defina TROPMOL_MODELS_DIR."
        )

    errors: list[str] = []
    for source_name, url in mirrors:
        if not quiet:
            print(
                f"[TropMol] Obtendo '{spec.filename}' via {source_name}...",
                file=sys.stderr,
            )
        try:
            _download_from_url(url, target_path, timeout=timeout, quiet=quiet)

            if verify_checksum and spec.sha256:
                if not verify_sha256(target_path, spec.sha256):
                    actual = compute_sha256(target_path)
                    target_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"Falha na verificação SHA-256: esperado {spec.sha256}, "
                        f"obtido {actual}."
                    )

            if not quiet:
                print(f"[TropMol] Artefato salvo em: {target_path}", file=sys.stderr)
            return target_path

        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            errors.append(f"{source_name} ({url}): {exc}")
            if not quiet:
                print(
                    f"[TropMol] Falha em {source_name}: {exc}. Tentando próximo espelho...",
                    file=sys.stderr,
                )

    joined_errors = "\n  - ".join(errors)
    raise RuntimeError(
        f"Não foi possível baixar '{spec.filename}' de nenhum espelho:\n  - {joined_errors}"
    )
