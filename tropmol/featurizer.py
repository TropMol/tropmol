"""Extração da representação híbrida completa (RDKit 2D + ECFP4 + Avalon + MACCS)."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

_RDKIT_DESC_MAP: dict[str, Callable[[Chem.Mol], float]] = dict(Descriptors.descList)


class HybridFeaturizer:
    """Calcula exatamente o vetor híbrido especificado em ``feature_spec`` do artefato.

    Mantém ordem de colunas idêntica à usada no treinamento de produção e proíbe
    imputação silenciosa de NaN/Inf.
    """

    def __init__(self, feature_spec: dict[str, Any]) -> None:
        self.rdkit_desc_names: list[str] = list(feature_spec["rdkit_desc_names"])
        self.ecfp4_radius: int = int(feature_spec["ecfp4_radius"])
        self.ecfp4_nbits: int = int(feature_spec["ecfp4_nbits"])
        self.avalon_nbits: int = int(feature_spec["avalon_nbits"])

        self.ecfp4_active_bits: np.ndarray = np.asarray(
            feature_spec["ecfp4_active_bits"],
            dtype=np.int32,
        )
        self.avalon_active_bits: np.ndarray = np.asarray(
            feature_spec["avalon_active_bits"],
            dtype=np.int32,
        )
        self.maccs_active_bits: np.ndarray = np.asarray(
            feature_spec["maccs_active_bits"],
            dtype=np.int32,
        )
        self.feature_names: list[str] = list(feature_spec["feature_names"])
        self.block_slices: dict[str, tuple[int, int]] = {
            key: (int(val[0]), int(val[1]))
            for key, val in feature_spec["block_slices"].items()
        }

        missing = [name for name in self.rdkit_desc_names if name not in _RDKIT_DESC_MAP]
        if missing:
            raise ValueError(
                f"Descritores RDKit ausentes nesta versão do RDKit: {missing}"
            )

        self._rdkit_funcs = [_RDKIT_DESC_MAP[name] for name in self.rdkit_desc_names]
        self._morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.ecfp4_radius,
            fpSize=self.ecfp4_nbits,
        )

    @property
    def n_features(self) -> int:
        """Retorna o número total de features do vetor híbrido."""
        return len(self.feature_names)

    def transform_mols(self, mols: Sequence[Chem.Mol]) -> tuple[np.ndarray, np.ndarray]:
        """Extrai matriz híbrida (float32) e ECFP4 completo (uint8, 2048b) para o AD.

        Args:
            mols: Sequência de objetos ``Chem.Mol`` já padronizados.

        Returns:
            Tupla ``(X_hybrid, X_ecfp4_full)``.
        """
        n_mols = len(mols)
        if n_mols == 0:
            return (
                np.empty((0, self.n_features), dtype=np.float32),
                np.empty((0, self.ecfp4_nbits), dtype=np.uint8),
            )

        x_rdkit = np.empty((n_mols, len(self._rdkit_funcs)), dtype=np.float32)
        x_ecfp4 = np.zeros((n_mols, self.ecfp4_nbits), dtype=np.uint8)
        x_avalon = np.zeros((n_mols, self.avalon_nbits), dtype=np.uint8)
        x_maccs = np.zeros((n_mols, 167), dtype=np.uint8)

        for idx, mol in enumerate(mols):
            for col_idx, desc_fn in enumerate(self._rdkit_funcs):
                value = float(desc_fn(mol))
                if not np.isfinite(value):
                    desc_name = self.rdkit_desc_names[col_idx]
                    raise ValueError(
                        f"Valor não finito ({value}) gerado no descritor '{desc_name}' "
                        f"para a molécula de índice {idx}."
                    )
                x_rdkit[idx, col_idx] = value

            DataStructs.ConvertToNumpyArray(
                self._morgan_gen.GetFingerprint(mol),
                x_ecfp4[idx],
            )
            DataStructs.ConvertToNumpyArray(
                pyAvalonTools.GetAvalonFP(mol, nBits=self.avalon_nbits),
                x_avalon[idx],
            )
            DataStructs.ConvertToNumpyArray(
                MACCSkeys.GenMACCSKeys(mol),
                x_maccs[idx],
            )

        x_hybrid = np.hstack(
            [
                x_rdkit,
                x_ecfp4[:, self.ecfp4_active_bits].astype(np.float32),
                x_avalon[:, self.avalon_active_bits].astype(np.float32),
                x_maccs[:, self.maccs_active_bits].astype(np.float32),
            ]
        )
        return x_hybrid, x_ecfp4
