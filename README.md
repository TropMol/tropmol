<div align="center">

# TropMol v2.0

**Unified Consensus QSAR Library with Calibrated Applicability Domain, Adaptive Conformal Uncertainty, and SHAP Interpretability**

[![Open Caipora in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TropMol/tropmol/blob/main/notebooks/TropMol_Caipora_v2.ipynb)
[![Open Boitatá in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TropMol/tropmol/blob/main/notebooks/TropMol_Boitata_v2.ipynb)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-F59E0B?style=flat-square)](LICENSE)
[![Models & Data: CC BY 4.0](https://img.shields.io/badge/Models%20%26%20Data-CC%20BY%204.0-1682D4?style=flat-square)](https://creativecommons.org/licenses/by/4.0/)

</div>

---

**TropMol v2.0** provides production-ready, OECD-validated consensus QSAR regression models (`0.5 * HistGradientBoostingRegressor + 0.5 * sparse RBF SVR`) trained on 100% of rigorously curated 2D datasets. Pre-trained `.joblib` model artifacts are decoupled from Git history and downloaded automatically on first use with **SHA-256 verification** (GitHub Releases primary mirror + Zenodo fallback).

## Available Modules & Benchmark Summary

| Module | Target | Curated $N$ | Artifact Size | Blind Test $R^2_{\text{ext}}$ (All / In-AD $\ge 0.35$) | Scaffold Split $R^2_{\text{ext}}$ (All / In-AD $\ge 0.35$) | 100% OOF $Q^2$ (KFold / Scaffold) | Interactive Notebook |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Caipora`** | *T. cruzi* Cruzain ($\text{pIC}_{50}$) | 5,248 | 3.56 MB | 0.767 / **0.790** | 0.750 / **0.786** | **0.769** / **0.683** | [Open in Colab](https://colab.research.google.com/github/TropMol/tropmol/blob/main/notebooks/TropMol_Caipora_v2.ipynb) |
| **`Boitata`** | Acetylcholinesterase — AChE ($\text{pIC}_{50}$) | 12,636 | 5.61 MB | 0.767 / **0.778** | 0.577 / **0.627** | **0.764** / **0.614** | [Open in Colab](https://colab.research.google.com/github/TropMol/tropmol/blob/main/notebooks/TropMol_Boitata_v2.ipynb) |

## Installation

```bash
pip install "git+https://github.com/TropMol/tropmol.git"

# With optional local SHAP explainability:
pip install "tropmol[shap] @ git+https://github.com/TropMol/tropmol.git"
```

> **Runtime compatibility note:** v2.0.0 `.joblib` artifacts were serialized under `Python 3.13`, `NumPy 2.4.6`, and `scikit-learn 1.6.1`. Accordingly, `pyproject.toml` pins `numpy>=2.0` and `scikit-learn>=1.6.0,<1.7` to prevent deserialization mismatches.

## Quick Start (Python API)

```python
from tropmol import Boitata, Caipora

# Automatically downloads caipora_v2.joblib (3.56 MB) and verifies SHA-256
caipora = Caipora()
res = caipora.predict("CC(=O)C(C)N1CCC(N(c2ccc(C(F)(F)F)cc2)c2cccnc2)CC1", confidence="90%")
print(caipora.format_report(res))

# Batch prediction (returns pandas.DataFrame) with conservative scaffold-calibrated intervals
boitata = Boitata(conformal_profile="oof_scaffold")
df = boitata.predict_batch([
    "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2",
    "Nc1c2c(nc3ccccc13)CCCC2",
])
print(df[["pIC50", "ic50_uM", "interval_low", "interval_high", "ad_status"]])

# Optional local SHAP explanation (requires `pip install shap`)
exp = caipora.explain("CC(=O)C(C)N1CCC(N(c2ccc(C(F)(F)F)cc2)c2cccnc2)CC1")
print(exp.block_contributions_pct)
```

## Command-Line Interface (CLI)

```bash
tropmol list
tropmol download --module all
tropmol predict --module caipora --smiles "CC(=O)C(C)N1CCC(N(c2ccc(C(F)(F)F)cc2)c2cccnc2)CC1"
tropmol predict --module boitata --input molecules.csv --output predictions.csv
tropmol info --module caipora
tropmol sha256 caipora_v2.joblib
```

## Repository Structure

```text
tropmol/
├── pyproject.toml                # Package metadata, dependencies, and CLI entry point
├── CITATION.cff                  # GitHub "Cite this repository" metadata
├── LICENSE                       # MIT License (source code)
├── notebooks/
│   ├── TropMol_Caipora_v2.ipynb  # Public Google Colab notebook for Cruzain (Caipora)
│   └── TropMol_Boitata_v2.ipynb  # Public Google Colab notebook for AChE (Boitatá)
├── scripts/
│   └── train_production_v2.py    # 100%-data production training & OOF conformal calibration
├── tropmol/                      # Core Python package
└── tests/
    └── test_tropmol.py           # Unit & integration test suite
```

## License

* **Source code:** [MIT License](LICENSE).
* **Pre-trained model artifacts (`.joblib`) & curated datasets (Zenodo):** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Citation

If you use **TropMol** in your research, please cite this repository (`CITATION.cff`) and the publication corresponding to the module(s) used:

* **TropMol-Boitatá (AChE):**
  Döring, T. H. *TropMol: a cloud-based web tool for virtual screening and early-stage prediction of acetylcholinesterase inhibitors using machine learning*. **Organic & Biomolecular Chemistry**, 2026, 24(9), 1868–1876.
* **TropMol-Caipora (Cruzain):**
  Döring, T. H. *TropMol-Caipora: A Cloud-Based Web Tool to Predict Cruzain Inhibitors by Machine Learning*. **ACS Omega**, 2026. DOI: [`10.1021/acsomega.5c08795`](https://doi.org/10.1021/acsomega.5c08795)

<details>
<summary><strong>BibTeX</strong></summary>

```bibtex
@article{Doring2026TropMolBoitata,
  author  = {D{\"o}ring, Thiago Henrique},
  title   = {TropMol: a cloud-based web tool for virtual screening and early-stage prediction of acetylcholinesterase inhibitors using machine learning},
  journal = {Organic \& Biomolecular Chemistry},
  year    = {2026},
  volume  = {24},
  number  = {9},
  pages   = {1868--1876}
}

@article{Doring2026TropMolCaipora,
  author  = {D{\"o}ring, Thiago Henrique},
  title   = {TropMol-Caipora: A Cloud-Based Web Tool to Predict Cruzain Inhibitors by Machine Learning},
  journal = {ACS Omega},
  year    = {2026},
  doi     = {10.1021/acsomega.5c08795}
}
```

</details>
