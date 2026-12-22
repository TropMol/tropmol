"""TropMol v2.0 MCP Server (Streamable HTTP, stateless)."""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from typing import Any, Literal

from rdkit import Chem
from starlette.requests import Request
from starlette.responses import JSONResponse

from mcp.server.fastmcp import FastMCP

try:
    from mcp.server.transport_security import TransportSecuritySettings
except ImportError:
    TransportSecuritySettings = None  # type: ignore[assignment]

from tropmol import Boitata, Caipora, __version__, standardize_smiles

PORT = int(os.environ.get("PORT", "7860"))
MAX_BATCH_SIZE = 50
ZENODO_CONCEPT_DOI = "10.5281/zenodo.25538988"

_fastmcp_kwargs: dict[str, Any] = {
    "name": "TropMol",
    "instructions": (
        "Consensus QSAR server (HGB + sparse RBF SVR) for Trypanosoma cruzi cruzain "
        "(TropMol-Caipora) and acetylcholinesterase / AChE (TropMol-Boitatá). "
        "Always report predicted pIC50, conformal confidence interval, estimated IC50, "
        "and Applicability Domain (AD) status. Warn the user clearly whenever AD is "
        "OUT_OF_AD or MODERATE_AD."
    ),
    "host": "0.0.0.0",
    "port": PORT,
    "stateless_http": True,
}
if TransportSecuritySettings is not None:
    _fastmcp_kwargs["transport_security"] = TransportSecuritySettings(
        enable_dns_rebinding_protection=False
    )

mcp = FastMCP(**_fastmcp_kwargs)

_MODELS: dict[str, Any] = {}


def _get_model(module_name: Literal["caipora", "boitata"]) -> Any:
    """Lazy-loads and caches Caipora or Boitatá in memory."""
    if module_name not in _MODELS:
        _MODELS[module_name] = Caipora() if module_name == "caipora" else Boitata()
    return _MODELS[module_name]


def _resolve_smiles_input(query: str) -> tuple[str, str | None]:
    """Returns (smiles, resolved_from_name). Queries PubChem if input is not a valid SMILES."""
    raw = query.strip()
    if not raw:
        raise ValueError("Empty molecule query.")

    if Chem.MolFromSmiles(raw) is not None:
        return raw, None

    encoded = urllib.parse.quote(raw, safe="")
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{encoded}"
        "/property/CanonicalSMILES,IsomericSMILES,ConnectivitySMILES/JSON"
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"tropmol-mcp/{__version__}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        props = payload["PropertyTable"]["Properties"][0]
        for key in ("CanonicalSMILES", "SMILES", "ConnectivitySMILES", "IsomericSMILES"):
            if key in props and props[key]:
                return str(props[key]), raw
    except Exception as exc:
        raise ValueError(
            f"Input '{raw}' is not a valid SMILES and could not be resolved via PubChem: {exc}"
        ) from exc

    raise ValueError(f"PubChem did not return a SMILES string for '{raw}'.")


@mcp.custom_route("/", methods=["GET"])
@mcp.custom_route("/health", methods=["GET"])
async def health_check(_request: Request) -> JSONResponse:
    """Health check endpoint for Hugging Face Spaces, Cloud Run, and Docker."""
    return JSONResponse(
        {
            "status": "ok",
            "service": "tropmol-mcp",
            "tropmol_version": __version__,
            "mcp_endpoint": "/mcp",
            "modules_loaded": sorted(_MODELS.keys()),
            "doi": ZENODO_CONCEPT_DOI,
        }
    )


@mcp.tool()
def predict_molecule(
    molecule: str,
    module: Literal["caipora", "boitata", "both"] = "caipora",
    confidence: Literal["80%", "90%", "95%"] = "90%",
    conformal_profile: Literal["oof_kfold", "oof_scaffold"] = "oof_kfold",
) -> dict[str, Any]:
    """Predicts pIC50, IC50, conformal interval, and Applicability Domain for a single molecule."""
    smiles, resolved_name = _resolve_smiles_input(molecule)
    targets: tuple[Literal["caipora", "boitata"], ...] = (
        ("caipora", "boitata") if module == "both" else (module,)
    )

    predictions: dict[str, Any] = {}
    for target in targets:
        model = _get_model(target)
        res = model.predict(
            smiles,
            confidence=confidence,
            conformal_profile=conformal_profile,
        )
        predictions[target] = {
            "result": res.to_dict(),
            "report": model.format_report(res),
        }

    return {
        "query": molecule,
        "resolved_from_pubchem": resolved_name is not None,
        "input_smiles": smiles,
        "tropmol_version": __version__,
        "predictions": predictions,
    }


@mcp.tool()
def predict_batch(
    smiles_list: list[str],
    module: Literal["caipora", "boitata"] = "caipora",
    confidence: Literal["80%", "90%", "95%"] = "90%",
    conformal_profile: Literal["oof_kfold", "oof_scaffold"] = "oof_kfold",
) -> dict[str, Any]:
    """Runs consensus QSAR predictions for a batch of SMILES (up to 50 molecules), sorted by pIC50."""
    if not smiles_list:
        raise ValueError("smiles_list cannot be empty.")
    if len(smiles_list) > MAX_BATCH_SIZE:
        raise ValueError(
            f"Batch size {len(smiles_list)} exceeds the MCP limit of {MAX_BATCH_SIZE} molecules."
        )

    model = _get_model(module)
    df = model.predict_batch(
        smiles_list,
        confidence=confidence,
        conformal_profile=conformal_profile,
    )
    df_sorted = df.sort_values(by="pIC50", ascending=False, na_position="last")

    return {
        "module": module,
        "count": len(df_sorted),
        "valid_count": int(df_sorted["is_valid"].sum()),
        "confidence": confidence,
        "conformal_profile": conformal_profile,
        "results": df_sorted.to_dict(orient="records"),
    }


@mcp.tool()
def explain_molecule(
    molecule: str,
    module: Literal["caipora", "boitata"] = "caipora",
    top_k: int = 8,
) -> dict[str, Any]:
    """Computes local SHAP feature attributions (HGB component) for a molecule."""
    smiles, resolved_name = _resolve_smiles_input(molecule)
    model = _get_model(module)
    explanation = model.explain(smiles, top_k=max(1, min(int(top_k), 20)))

    return {
        "query": molecule,
        "resolved_from_pubchem": resolved_name is not None,
        "input_smiles": smiles,
        "module": module,
        "base_value": explanation.base_value,
        "hgb_prediction": explanation.hgb_prediction,
        "block_contributions_pct": explanation.block_contributions_pct,
        "top_positive_features": [
            {"feature": f, "shap_value": sv, "feature_value": fv}
            for f, sv, fv in explanation.top_positive_features
        ],
        "top_negative_features": [
            {"feature": f, "shap_value": sv, "feature_value": fv}
            for f, sv, fv in explanation.top_negative_features
        ],
    }


@mcp.tool()
def standardize_molecule(smiles: str) -> dict[str, Any]:
    """Applies TropMol v2.0 2D chemical standardization (desalting, neutralization, tautomerism)."""
    res = standardize_smiles(smiles)
    return {
        "input_smiles": res.input_smiles,
        "canonical_smiles": res.canonical_smiles,
        "is_valid": res.is_valid,
        "exotic_elements": list(res.exotic_elements),
        "warnings": list(res.warnings),
        "error": res.error,
    }


@mcp.tool()
def get_tropmol_info() -> dict[str, Any]:
    """Returns metadata, validation references, and DOI information for loaded TropMol modules."""
    return {
        "tropmol_version": __version__,
        "zenodo_concept_doi": ZENODO_CONCEPT_DOI,
        "repository": "https://github.com/TropMol/tropmol",
        "pypi": "https://pypi.org/project/tropmol/",
        "modules": {
            "caipora": _get_model("caipora").info(),
            "boitata": _get_model("boitata").info(),
        },
    }


def _warmup() -> None:
    """Preloads both QSAR models into memory before accepting HTTP requests."""
    _get_model("caipora")
    _get_model("boitata")


if __name__ == "__main__":
    if os.environ.get("TROPMOL_WARMUP", "0") == "1":
        _warmup()
    mcp.run(transport="streamable-http")
