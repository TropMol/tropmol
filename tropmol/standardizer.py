"""2D chemical standardization consistent with TropMol v2.0 Stage 1 curation."""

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
    """Detailed outcome of 2D standardization for an input SMILES string."""

    input_smiles: str
    canonical_smiles: str | None
    mol: Chem.Mol | None
    is_valid: bool
    exotic_elements: tuple[str, ...]
    warnings: tuple[str, ...]
    error: str | None = None


def detect_exotic_elements(mol: Chem.Mol) -> tuple[str, ...]:
    """Identifies chemical elements outside the classical organic RDKit subset."""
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
    """Applies 2D standardization (desalting, neutralization, tautomerism, flat 2D).

    Preserves non-classical elements (such as As, Fe, and Se) without dropping
    structures or silently substituting descriptors.

    Args:
        smiles: Input SMILES string.
        canonicalize_tautomer: If True, applies RDKit tautomer canonicalization.
        remove_stereo: If True, strips stereochemistry to produce flat 2D canonical SMILES.

    Returns:
        A ``StandardizationResult`` containing the RDKit molecule, canonical SMILES,
        detected exotic elements, and any warnings or errors.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return StandardizationResult(
            input_smiles=str(smiles),
            canonical_smiles=None,
            mol=None,
            is_valid=False,
            exotic_elements=(),
            warnings=(),
            error="Empty SMILES string or invalid type.",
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
            error=f"Invalid SMILES for RDKit parsing: '{raw_smiles}'.",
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
                    "Tautomer canonicalization was skipped for this structure; "
                    "keeping the neutralized standardized form."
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
            raise ValueError("Failed to reconstruct molecule after canonicalization.")
    except Exception as exc:
        return StandardizationResult(
            input_smiles=raw_smiles,
            canonical_smiles=None,
            mol=None,
            is_valid=False,
            exotic_elements=(),
            warnings=tuple(notes),
            error=f"Chemical standardization error: {exc}",
        )

    exotic = detect_exotic_elements(final_mol)
    if exotic:
        notes.append(
            f"Non-classical elements preserved in the hybrid representation: {', '.join(exotic)}."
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
