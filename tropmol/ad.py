"""Applicability Domain (AD) assessment via bit-exact Tanimoto similarity (ECFP4 2048 bits)."""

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
    """Applicability Domain assessment result for a queried molecule."""

    max_tanimoto: float
    status: str
    inside_ad: bool
    nearest_smiles: str
    nearest_pIC50: float
    warning: str | None


class ApplicabilityDomain:
    """Computes bit-exact maximum Tanimoto similarity and AD confidence tier."""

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
        """Classifies similarity into the three Stage 5 calibrated AD tiers."""
        if similarity < self.threshold_out:
            return (
                AD_STATUS_OUT,
                False,
                (
                    f"WARNING ({self.module_label}): molecule is OUTSIDE the "
                    f"Applicability Domain (Max Tanimoto = {similarity:.3f} < "
                    f"{self.threshold_out:.2f}). High-risk extrapolation; "
                    f"interpret this prediction with extreme caution."
                ),
            )

        if similarity < self.threshold_reliable:
            return (
                AD_STATUS_MODERATE,
                True,
                (
                    f"NOTICE ({self.module_label}): MODERATE Applicability Domain "
                    f"(Max Tanimoto = {similarity:.3f}, range {self.threshold_out:.2f}-"
                    f"{self.threshold_reliable:.2f}). Lower density of structural "
                    f"analogs in the training set."
                ),
            )

        return AD_STATUS_RELIABLE, True, None

    def evaluate_batch(self, x_ecfp4_full: np.ndarray) -> list[ADAssessment]:
        """Evaluates a batch of ECFP4 vectors (uint8, 2048 bits) against the reference set."""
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
