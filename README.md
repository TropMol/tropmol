<div align="center">

# TropMol v2.0

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-F59E0B?style=flat-square)](LICENSE)
[![Models & Data: CC BY 4.0](https://img.shields.io/badge/Models%20%26%20Data-CC%20BY%204.0-1682D4?style=flat-square)](https://creativecommons.org/licenses/by/4.0/)
[![PyPI version](https://img.shields.io/pypi/v/tropmol.svg)](https://pypi.org/project/tropmol/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25538988.svg)](https://doi.org/10.5281/zenodo.25538988)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

---

**TropMol v2.0** provides production-ready, OECD-validated consensus QSAR regression models (`0.5 * HistGradientBoostingRegressor + 0.5 * sparse RBF SVR`) trained on 100% of curated 2D datasets. Pre-trained `.joblib` model artifacts are decoupled from Git history and downloaded automatically on first use with **SHA-256 verification** (GitHub Releases primary mirror + Zenodo fallback).

## Available Modules & Benchmark Summary

| Module | Target | Curated N | Size | Blind Test R^2_ext (All/In-AD > 0.35)| Scaffold Split R^2_ext (All/In-AD > 0.35) | 100% OOF Q^2 (KFold / Scaffold) | Colab Notebook |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Caipora`** | *T. cruzi* Cruzain (pIC50) | 5,248 | 3.56 MB | 0.767 / **0.790** | 0.750 / **0.786** | **0.769** / **0.683** | [![Open Caipora in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TropMol/tropmol/blob/main/notebooks/TropMol_Caipora_v2.ipynb) |
| **`Boitata`** | Acetylcholinesterase — AChE (pIC50) | 12,636 | 5.61 MB | 0.767 / **0.778** | 0.577 / **0.627** | **0.764** / **0.614** | [![Open Boitatá in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TropMol/tropmol/blob/main/notebooks/TropMol_Boitata_v2.ipynb) |

## Installation

```bash
!pip install tropmol
```
or
```bash
!pip install "git+https://github.com/TropMol/tropmol.git"
```

# With optional local SHAP explainability:
```bash
!pip install "tropmol[shap]"
```
or

```bash
!pip install "tropmol[shap] @ git+https://github.com/TropMol/tropmol.git"
```

> **Runtime compatibility note:** v2.0.0 `.joblib` artifacts were serialized under `Python 3.13`, `NumPy 2.4.6`, and `scikit-learn 1.6.1`. Accordingly, `pyproject.toml` pins `numpy>=2.0` and `scikit-learn>=1.6.0,<1.7` to prevent deserialization mismatches.

## Quick Start (Python API)

```python
from tropmol import Boitata, Caipora

caipora = Caipora()
pred_c = caipora.predict("CC(=O)C(C)N1CCC(N(c2ccc(C(F)(F)F)cc2)c2cccnc2)CC1")
print(caipora.format_report(pred_c))

boitata = Boitata()
pred_b = boitata.predict("COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2")
print(boitata.format_report(pred_b))

# Optional local SHAP explanation (requires `pip install shap`)
exp = caipora.explain("CC(=O)C(C)N1CCC(N(c2ccc(C(F)(F)F)cc2)c2cccnc2)CC1")
print(exp.block_contributions_pct)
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
