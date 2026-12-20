"""Explicabilidade local opcional via SHAP (TreeExplainer sobre o modelo HGB)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ShapExplanation:
    """Explicação SHAP local para uma única molécula."""

    base_value: float
    hgb_prediction: float
    block_contributions_pct: dict[str, float]
    top_positive_features: tuple[tuple[str, float, float], ...]
    top_negative_features: tuple[tuple[str, float, float], ...]


def explain_single_hgb(
    hgb_model: Any,
    x_row: np.ndarray,
    feature_names: list[str],
    block_slices: dict[str, tuple[int, int]],
    *,
    top_k: int = 8,
) -> ShapExplanation:
    """Computa valores SHAP locais para uma molécula usando ``shap.TreeExplainer``.

    Args:
        hgb_model: Estimador ``HistGradientBoostingRegressor`` treinado.
        x_row: Vetor de features 1D ou 2D (1, n_features).
        feature_names: Nomes ordenados das features do modelo.
        block_slices: Dicionário com fatias ``(início, fim)`` por bloco de descritores.
        top_k: Quantidade de contribuições positivas e negativas mais fortes a retornar.

    Returns:
        Instância de ``ShapExplanation``.

    Raises:
        ImportError: Caso o pacote opcional ``shap`` não esteja instalado.
    """
    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            "O pacote opcional 'shap' é necessário para explicações locais. "
            "Instale com: pip install shap (ou pip install 'tropmol[shap]')."
        ) from exc

    x_2d = np.atleast_2d(np.asarray(x_row, dtype=np.float32))
    explainer = shap.TreeExplainer(hgb_model)
    shap_values = np.asarray(explainer.shap_values(x_2d), dtype=np.float64).ravel()
    expected = explainer.expected_value
    base_value = float(np.asarray(expected).ravel()[0])
    hgb_pred = float(hgb_model.predict(x_2d)[0])

    abs_vals = np.abs(shap_values)
    total_abs = float(np.sum(abs_vals)) + 1e-12
    block_pct = {
        block_name: round(float(np.sum(abs_vals[start:end]) / total_abs * 100.0), 2)
        for block_name, (start, end) in block_slices.items()
    }

    x_vals = x_2d.ravel()
    pos_indices = np.where(shap_values > 0.0)[0]
    pos_sorted = pos_indices[np.argsort(-shap_values[pos_indices])][:top_k]
    neg_indices = np.where(shap_values < 0.0)[0]
    neg_sorted = neg_indices[np.argsort(shap_values[neg_indices])][:top_k]

    top_pos = tuple(
        (feature_names[i], round(float(shap_values[i]), 4), round(float(x_vals[i]), 4))
        for i in pos_sorted
    )
    top_neg = tuple(
        (feature_names[i], round(float(shap_values[i]), 4), round(float(x_vals[i]), 4))
        for i in neg_sorted
    )

    return ShapExplanation(
        base_value=round(base_value, 4),
        hgb_prediction=round(hgb_pred, 4),
        block_contributions_pct=block_pct,
        top_positive_features=top_pos,
        top_negative_features=top_neg,
    )
