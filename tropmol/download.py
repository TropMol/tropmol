"""Automatic download and SHA-256 verification for ``.joblib`` artifacts."""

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
    """Computes the hexadecimal SHA-256 digest of a file on disk."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_sha256(file_path: str | os.PathLike[str], expected_sha256: str) -> bool:
    """Compares the computed SHA-256 digest of ``file_path`` against the expected hash."""
    actual = compute_sha256(file_path).lower()
    return actual == expected_sha256.strip().lower()


def _download_from_url(
    url: str,
    dest_path: Path,
    *,
    timeout: float,
    quiet: bool,
) -> None:
    """Downloads a URL to a temporary ``.part`` file and atomically moves it into place."""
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
                            f"\r  Downloading {dest_path.name}: "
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
    """Downloads a module ``.joblib`` artifact with GitHub Releases -> Zenodo fallback.

    Args:
        module_name: Registered module name (e.g., ``"caipora"``, ``"boitata"``).
        cache_dir: Local cache directory (default: ``~/.cache/tropmol/v2.0``).
        force: If True, forces a fresh download even if the file is already cached.
        verify_checksum: If True and ``spec.sha256`` is set, validates the SHA-256 digest.
        timeout: Maximum timeout (in seconds) per HTTP request.
        quiet: If True, suppresses progress messages on ``stderr``.

    Returns:
        Absolute ``Path`` to the downloaded and verified ``.joblib`` file in cache.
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
                f"[TropMol] Checksum mismatch in local cache '{target_path}'. "
                "Re-downloading...",
                file=sys.stderr,
            )

    mirrors = spec.mirror_urls()
    if not mirrors:
        raise RuntimeError(
            f"No public mirror URLs configured for module '{spec.module}'. "
            "Configure DEFAULT_GITHUB_REPO / DEFAULT_ZENODO_RECORD_ID in "
            "tropmol/registry.py, pass model_path='...', or set TROPMOL_MODELS_DIR."
        )

    errors: list[str] = []
    for source_name, url in mirrors:
        if not quiet:
            print(
                f"[TropMol] Fetching '{spec.filename}' from {source_name}...",
                file=sys.stderr,
            )
        try:
            _download_from_url(url, target_path, timeout=timeout, quiet=quiet)

            if verify_checksum and spec.sha256:
                if not verify_sha256(target_path, spec.sha256):
                    actual = compute_sha256(target_path)
                    target_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"SHA-256 verification failed: expected {spec.sha256}, "
                        f"got {actual}."
                    )

            if not quiet:
                print(f"[TropMol] Artifact saved to: {target_path}", file=sys.stderr)
            return target_path

        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            errors.append(f"{source_name} ({url}): {exc}")
            if not quiet:
                print(
                    f"[TropMol] Failed on {source_name}: {exc}. Trying next mirror...",
                    file=sys.stderr,
                )

    joined_errors = "\n  - ".join(errors)
    raise RuntimeError(
        f"Failed to download '{spec.filename}' from all mirrors:\n  - {joined_errors}"
    )
