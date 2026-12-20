"""Constantes globais e metadados de configuração do pacote TropMol v2.0."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np

PACKAGE_VERSION: Final[str] = "2.0.0"
EXPECTED_SCHEMA_VERSION: Final[str] = "2.0.0"

# Variáveis de ambiente e diretórios padrão de busca de artefatos .joblib
ENV_MODELS_DIR: Final[str] = "TROPMOL_MODELS_DIR"
DEFAULT_LOCAL_MODELS_DIR: Final[Path] = Path("tropmol_v2_production_models")
DEFAULT_DRIVE_MODELS_DIR: Final[Path] = Path(
    "/content/drive/MyDrive/TropMol/boitata_caipora/tropmol_v2_production_models"
)
DEFAULT_CACHE_MODELS_DIR: Final[Path] = Path.home() / ".cache" / "tropmol" / "v2.0"

# Mapeamento de módulos oficiais para nomes de artefato
MODULE_ARTIFACTS: Final[dict[str, str]] = {
    "caipora": "caipora_v2.joblib",
    "boitata": "boitata_v2.joblib",
}

# Limiares calibrados do Domínio de Aplicabilidade (Max Tanimoto, ECFP4 2048 bits)
AD_THRESHOLD_OUT: Final[float] = 0.35
AD_THRESHOLD_RELIABLE: Final[float] = 0.50

AD_STATUS_OUT: Final[str] = "OUT_OF_AD"
AD_STATUS_MODERATE: Final[str] = "MODERATE_AD"
AD_STATUS_RELIABLE: Final[str] = "RELIABLE_AD"

# Configurações padrão de Predição Conformal Adaptativa
DEFAULT_CONFIDENCE: Final[str] = "90%"
SUPPORTED_CONFIDENCES: Final[tuple[str, ...]] = ("80%", "90%", "95%")
DEFAULT_CONFORMAL_PROFILE: Final[str] = "oof_kfold"

# Parâmetros de padronização química 2D (espelham a curadoria da Etapa 1)
MAX_TAUTOMERS: Final[int] = 256
MAX_TAUTOMER_TRANSFORMS: Final[int] = 256
ORGANIC_CLASSICAL_ELEMENTS: Final[frozenset[str]] = frozenset(
    {"H", "B", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}
)

# Descritores RDKit excluídos na v2.0 (cargas de Gasteiger, BCUT2D e Ipc bruto)
EXCLUDED_RDKIT_DESCRIPTORS: Final[frozenset[str]] = frozenset(
    {
        "MaxPartialCharge",
        "MinPartialCharge",
        "MaxAbsPartialCharge",
        "MinAbsPartialCharge",
        "BCUT2D_MWHI",
        "BCUT2D_MWLOW",
        "BCUT2D_CHGHI",
        "BCUT2D_CHGLO",
        "BCUT2D_LOGPHI",
        "BCUT2D_LOGPLOW",
        "BCUT2D_MRHI",
        "BCUT2D_MRLOW",
        "Ipc",
    }
)

# Tabela de contagem de bits (popcount) para Tanimoto rápido via np.packbits
POPCNT_LUT: Final[np.ndarray] = np.array(
    [bin(i).count("1") for i in range(256)],
    dtype=np.uint16,
)
