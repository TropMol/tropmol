"""Consensus inference engine (HGB + sparse RBF SVR) and Adaptive Conformal Prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import pairwise_distances

from tropmol.constants import SUPPORTED_CONFIDENCES


def pic50_to_ic50_um(pic50: float) -> float:
    """Converts ``pIC50`` (-log10 IC50 in molar) to ``IC50`` in micromolar (uM)."""
    return float(10.0 ** (6.0 - float(pic50)))


def pic50_to_ic50_nm(pic50: float) -> float:
    """Converts ``pIC50`` (-log10 IC50 in molar) to ``IC50`` in nanomolar (nM)."""
    return float(10.0 ** (9.0 - float(pic50)))


def predict_svr_sparse(svr_bundle: dict[str, Any], x_query: np.ndarray) -> np.ndarray:
    """Runs exact RBF SVR inference from serialized sparse support vectors.

    Applies ``StandardScaler`` (clipped to saved bounds) strictly to the continuous
    RDKit 2D descriptor block, keeping binary fingerprint bits on the 0/1 scale.
    """
    n_rdkit = int(svr_bundle["n_rdkit"])
    clip_low, clip_high = svr_bundle["clip_bounds"]

    q_rdkit = np.clip(
        svr_bundle["scaler_rdkit"].transform(x_query[:, :n_rdkit]),
        clip_low,
        clip_high,
    ).astype(np.float32)
    q_fp = x_query[:, n_rdkit:].astype(np.float32)

    d2_rdkit = pairwise_distances(
        q_rdkit,
        svr_bundle["sv_rdkit_scaled"],
        metric="sqeuclidean",
    )
    q_fp_norm2 = np.sum(q_fp, axis=1).astype(np.float32)
    dot_fp = q_fp @ svr_bundle["sv_fp_csr"].T
    d2_total = np.maximum(
        0.0,
        d2_rdkit
        + q_fp_norm2[:, None]
        + svr_bundle["sv_fp_norm2"][None, :]
        - 2.0 * dot_fp,
    )

    kernel_values = np.exp(-float(svr_bundle["gamma"]) * d2_total.astype(np.float64))
    preds = (kernel_values @ svr_bundle["dual_coef"]) + float(svr_bundle["intercept"])
    return np.asarray(preds, dtype=np.float64)


def predict_consensus(
    models_bundle: dict[str, Any],
    x_query: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes weighted consensus predictions alongside standalone HGB and SVR outputs."""
    weights = models_bundle.get("consensus_weights", {"hgb": 0.5, "svr": 0.5})
    w_hgb = float(weights["hgb"])
    w_svr = float(weights["svr"])

    pred_hgb = np.asarray(models_bundle["hgb"].predict(x_query), dtype=np.float64)
    pred_svr = predict_svr_sparse(models_bundle["svr"], x_query)
    pred_consensus = w_hgb * pred_hgb + w_svr * pred_svr
    return pred_consensus, pred_hgb, pred_svr


def compute_conformal_half_widths(
    conformal_bundle: dict[str, Any],
    disagreement: np.ndarray,
    max_tanimoto: np.ndarray,
    *,
    profile: str | None = None,
    confidence: str = "90%",
) -> tuple[np.ndarray, np.ndarray]:
    """Computes adaptive ``sigma`` and conformal half-width for the requested confidence level.

    Stage 5 calibrated formula:
        ``sigma = |HGB - SVR| + c_tanimoto * (1 - MaxTanimoto) + c_floor``
    """
    if confidence not in SUPPORTED_CONFIDENCES:
        raise ValueError(
            f"Invalid confidence level: '{confidence}'. "
            f"Supported options: {SUPPORTED_CONFIDENCES}."
        )

    selected_profile = profile or str(conformal_bundle["default_profile"])
    profiles = conformal_bundle["profiles"]
    if selected_profile not in profiles:
        available = tuple(profiles.keys())
        raise ValueError(
            f"Conformal profile '{selected_profile}' is not available in this artifact. "
            f"Available profiles: {available}."
        )

    c_tanimoto = float(conformal_bundle["sigma_c_tanimoto"])
    c_floor = float(conformal_bundle["sigma_c_floor"])
    q_value = float(profiles[selected_profile]["adaptive_q"][confidence])

    sigma = disagreement + c_tanimoto * (1.0 - max_tanimoto) + c_floor
    half_width = q_value * sigma
    return np.asarray(sigma, dtype=np.float64), np.asarray(half_width, dtype=np.float64)
