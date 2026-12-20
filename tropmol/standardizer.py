"""Padronização química 2D consistente com a curadoria da Etapa 1 do TropMol v2.0."""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from tropmol.constants import (
    MAX_TAUTOMERS,
    MAX_TAUTOMER_TRANSFORMS,
    ORGANIC_CLASSICAL_ELEMENTS,
)

RDLogger.DisableLog("rdApp.*")

_LARGEST_FRAGMENT_CHOOSER = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()
_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()
_TAUTOMER_ENUMERATOR.SetMaxTautomers(MAX_TAUTOMERS)
_TAUTOMER_ENUMERATOR.SetMaxTransforms(MAX_TAUTOMER_TRANSFORMS)


@dataclass(frozen=True)
class StandardizationResult:
    """Resultado detalhado da padronização 2D de uma estrutura SMILES."""

    input_smiles: str
    canonical_smiles: str | None
    mol: Chem.Mol | None
    is_valid: bool
    exotic_elements: tuple[str, ...]
    warnings: tuple[str, ...]
    error: str | None = None


def detect_exotic_elements(mol: Chem.Mol) -> tuple[str, ...]:
    """Identifica elementos químicos fora do conjunto orgânico clássico do RDKit."""
    exotic = sorted(
        {
            atom.GetSymbol()
            for atom in mol.GetAtoms()
            if atom.GetSymbol() not in ORGANIC_CLASSICAL_ELEMENTS
        }
    )
    return tuple(exotic)


def standardize_smiles(
    smiles: str,
    *,
    canonicalize_tautomer: bool = True,
    remove_stereo: bool = True,
) -> StandardizationResult:
    """Aplica padronização 2D (dessalinização, neutralização, tautômero e 2D plano).

    Preserva integralmente elementos não clássicos (como As, Fe e Se) sem descarte
    nem substituição silenciosa de descritores.

    Args:
        smiles: Cadeia SMILES de entrada.
        canonicalize_tautomer: Se True, aplica canonização de tautômeros do RDKit.
        remove_stereo: Se True, remove estereoquímica para gerar SMILES 2D canônico.

    Returns:
        Instância de ``StandardizationResult`` contendo molécula RDKit, SMILES canônico,
        elementos exóticos detectados e eventuais avisos ou erros.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return StandardizationResult(
            input_smiles=str(smiles),
            canonical_smiles=None,
            mol=None,
            is_valid=False,
            exotic_elements=(),
            warnings=(),
            error="SMILES vazio ou tipo inválido.",
        )

    raw_smiles = smiles.strip()
    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        return StandardizationResult(
            input_smiles=raw_smiles,
            canonical_smiles=None,
            mol=None,
            is_valid=False,
            exotic_elements=(),
            warnings=(),
            error=f"SMILES inválido para parsing no RDKit: '{raw_smiles}'.",
        )

    notes: list[str] = []

    try:
        mol = rdMolStandardize.Cleanup(mol)
        mol = _LARGEST_FRAGMENT_CHOOSER.choose(mol)
        mol = _UNCHARGER.uncharge(mol)

        if canonicalize_tautomer:
            try:
                mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
            except Exception:
                notes.append(
                    "Canonização de tautômero ignorada para esta estrutura; "
                    "mantida a forma padronizada neutralizada."
                )

        if remove_stereo:
            Chem.RemoveStereochemistry(mol)

        canonical_smiles = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=not remove_stereo,
        )
        final_mol = Chem.MolFromSmiles(canonical_smiles)
        if final_mol is None:
            raise ValueError("Falha ao reconstruir molécula após canonização.")
    except Exception as exc:
        return StandardizationResult(
            input_smiles=raw_smiles,
            canonical_smiles=None,
            mol=None,
            is_valid=False,
            exotic_elements=(),
            warnings=tuple(notes),
            error=f"Erro na padronização química: {exc}",
        )

    exotic = detect_exotic_elements(final_mol)
    if exotic:
        notes.append(
            f"Elementos não clássicos preservados na representação híbrida: {', '.join(exotic)}."
        )

    return StandardizationResult(
        input_smiles=raw_smiles,
        canonical_smiles=canonical_smiles,
        mol=final_mol,
        is_valid=True,
        exotic_elements=exotic,
        warnings=tuple(notes),
        error=None,
    )
