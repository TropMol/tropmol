"""Avaliação do Domínio de Aplicabilidade (AD) via Tanimoto (ECFP4 2048 bits)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from tropmol.constants import (
    AD_STATUS_MODERATE,
    AD_STATUS_OUT,
    AD_STATUS_RELIABLE,
    AD_THRESHOLD_OUT,
    AD_THRESHOLD_RELIABLE,
    POPCNT_LUT,
)


@dataclass(frozen=True)
class ADAssessment:
    """Resultado do Domínio de Aplicabilidade para uma molécula consultada."""

    max_tanimoto: float
    status: str
    inside_ad: bool
    nearest_smiles: str
    nearest_pIC50: float
    warning: str | None


class ApplicabilityDomain:
    """Calcula similaridade máxima de Tanimoto (bit-exata) e faixa de confiança do AD."""

    def __init__(self, ad_bundle: dict[str, Any], module_label: str) -> None:
        self.module_label = module_label
        self.ref_packed: np.ndarray = np.asarray(
            ad_bundle["ref_ecfp4_packed"],
            dtype=np.uint8,
        )
        self.ref_popcnt: np.ndarray = np.asarray(
            ad_bundle["ref_ecfp4_popcnt"],
            dtype=np.float32,
        )
        self.ref_smiles: list[str] = list(ad_bundle["ref_smiles"])
        self.ref_pic50: np.ndarray = np.asarray(
            ad_bundle["ref_pIC50"],
            dtype=np.float32,
        )

        thresholds = ad_bundle.get("thresholds", {})
        self.threshold_out: float = float(
            thresholds.get("out_of_ad_lt", AD_THRESHOLD_OUT)
        )
        self.threshold_reliable: float = float(
            thresholds.get("reliable_ad_ge", AD_THRESHOLD_RELIABLE)
        )

    def classify(self, similarity: float) -> tuple[str, bool, str | None]:
        """Classifica a similaridade nas três faixas calibradas na Etapa 5."""
        if similarity < self.threshold_out:
            return (
                AD_STATUS_OUT,
                False,
                (
                    f"ATENÇÃO ({self.module_label}): molécula FORA do Domínio de "
                    f"Aplicabilidade (Max Tanimoto = {similarity:.3f} < "
                    f"{self.threshold_out:.2f}). Extrapolação de alto risco; "
                    f"interprete a predição com extrema cautela."
                ),
            )

        if similarity < self.threshold_reliable:
            return (
                AD_STATUS_MODERATE,
                True,
                (
                    f"AVISO ({self.module_label}): Domínio de Aplicabilidade MODERADO "
                    f"(Max Tanimoto = {similarity:.3f}, faixa {self.threshold_out:.2f}-"
                    f"{self.threshold_reliable:.2f}). Menor densidade de análogos "
                    f"estruturais na base de treino."
                ),
            )

        return AD_STATUS_RELIABLE, True, None

    def evaluate_batch(self, x_ecfp4_full: np.ndarray) -> list[ADAssessment]:
        """Avalia um lote de vetores ECFP4 (uint8, 2048 bits) contra toda a base."""
        if len(x_ecfp4_full) == 0:
            return []

        q_packed = np.packbits(x_ecfp4_full.astype(np.uint8), axis=1)
        q_popcnt = x_ecfp4_full.sum(axis=1).astype(np.float32)

        assessments: list[ADAssessment] = []
        for idx in range(len(q_packed)):
            intersection = POPCNT_LUT[
                np.bitwise_and(self.ref_packed, q_packed[idx])
            ].sum(axis=1).astype(np.float32)
            denominator = q_popcnt[idx] + self.ref_popcnt - intersection
            sims = np.where(denominator > 0.0, intersection / denominator, 0.0)

            best_idx = int(np.argmax(sims))
            max_sim = float(sims[best_idx])
            status, inside_ad, warning = self.classify(max_sim)

            assessments.append(
                ADAssessment(
                    max_tanimoto=max_sim,
                    status=status,
                    inside_ad=inside_ad,
                    nearest_smiles=self.ref_smiles[best_idx],
                    nearest_pIC50=float(self.ref_pic50[best_idx]),
                    warning=warning,
                )
            )

        return assessments
