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


## Remote MCP Server

TropMol is publicly available as a remote **Model Context Protocol (MCP)** server. Anyone can connect an MCP-compatible AI client (such as Gemini CLI, VS Code / GitHub Copilot, or Cursor) directly to the hosted endpoint without installing Python, RDKit, `scikit-learn`, `shap`, or downloading `.joblib` model files locally.

### Server Details

| Parameter | Value |
| :--- | :--- |
| **MCP Endpoint** | `https://tropmol-mcp.onrender.com/mcp` |
| **Health Check** | `https://tropmol-mcp.onrender.com/health` |
| **Transport** | Streamable HTTP (`http`) |
| **Authentication** | None (public access) |
| **Version / DOI** | TropMol `2.0.2` (`10.5281/zenodo.25538988`) |
| **Exposed Tools** | `predict_molecule`, `predict_batch`, `explain_molecule`, `standardize_molecule`, `get_tropmol_info` |

> **Cold-Start Note:** The public server runs on Render's free tier (`0.1 CPU`, `512 MB RAM`) and spins down after periods of inactivity. Before your first query, open `https://tropmol-mcp.onrender.com/health` in your browser and wait for `"status": "ok"` (typically 50–60 seconds on a cold start) to prevent client timeouts.

---
## Web Agents
---
### Option 1: Gemini Web (Custom Connector)

You can connect TropMol directly to the Gemini web interface without installing any local CLI or IDE extension *(availability of custom MCP connectors may vary by account or plan)*.

1. **Wake the server (cold start):** Open `https://tropmol-mcp.onrender.com/health` in your browser and wait for `"status": "ok"` (typically 50–60 seconds after inactivity) so tool discovery does not time out.
2. **Add a custom connector:** Navigate to [gemini.google.com/customize/connectors](https://gemini.google.com/customize/connectors), open the **Connectors** tab, and click **+ Custom**.
3. **Configure the server fields:**
   * **Name:** `TropMol`
   * **Server URL:** `https://tropmol-mcp.onrender.com/mcp`
   * **Authentication:** None
   * **Description** *(if requested)*: `QSAR predictions (Caipora and Boitatá) and SHAP explainability for small molecules.`
4. **Save and enable:** Confirm that **TropMol** is listed and enabled under **Installed**.

#### Usage

* **Persistent availability:** Once enabled in your account, the connector remains available across new conversations—there is no need to re-enable it in each chat.
* **Tool invocation:** No special syntax or `@` mention is required. Ask in natural language and approve tool execution when prompted. Explicitly mentioning **TropMol**, **Caipora**, or **Boitatá** ensures Gemini calls the live server (`predict_molecule`, `predict_batch`, `explain_molecule`, `standardize_molecule`, or `get_tropmol_info`) instead of answering from general knowledge.
* **Inactivity timeout:** If the Render free-tier instance has spun down, the first tool call in a new chat may take ~50–60 seconds or time out; simply retry the request once the server wakes up.

#### Example Prompt

> `Use TropMol to predict the potency of donepezil against AChE (boitata module) and compute SHAP explainability for the top 5 descriptors.`

---
### Option 2: ChatGPT Web (Custom MCP Server)

You can connect TropMol to the ChatGPT web interface as a custom remote MCP server *(availability depends on your ChatGPT plan and workspace permissions)*.

1. **Wake the server (cold start):** Open `https://tropmol-mcp.onrender.com/health` in your browser and wait for `"status": "ok"` (typically 50–60 seconds after inactivity) so tool discovery does not time out.
2. **Open custom MCP setup:** Go to [chatgpt.com/plugins](https://chatgpt.com/plugins), click **`+`**, and select **Add custom MCP server** *(if this option is not shown, enable **Developer mode** first under **Settings → Security and sign-in** or **Settings → Connectors → Advanced**)*.
3. **Configure the server fields:**
   * **Name:** `TropMol`
   * **Description** *(optional)*: `QSAR predictions (Caipora and Boitatá) and SHAP explainability for small molecules.`
   * **Connection / Server URL:** `https://tropmol-mcp.onrender.com/mcp`
   * **Authentication:** None / No authentication
4. **Create and install:** Review and check **I understand and want to continue**, click **Create as a plugin** (or **Create**), review the discovered tools, and install/enable the plugin.

#### Usage

* **Chat activation:** Open a standard new conversation (avoid temporary chats), type `@` in the prompt box to select **TropMol**, or enable it from the **`+`** menu in the composer.
* **Tool invocation:** Ask in natural language and confirm tool calls when prompted. Explicitly mentioning **TropMol**, **Caipora**, or **Boitatá** helps ensure ChatGPT invokes the live MCP tools (`predict_molecule`, `predict_batch`, `explain_molecule`, `standardize_molecule`, or `get_tropmol_info`).
* **Inactivity timeout:** If the Render free-tier instance has spun down, the first tool call may take ~50–60 seconds or time out; simply retry once the server wakes up.

#### Example Prompt

> `@TropMol Use TropMol to predict the potency of donepezil against AChE (boitata module) and compute SHAP explainability for the top 5 descriptors.`


---

### Option 3: Claude Web (Custom Connector)

You can connect TropMol directly to [claude.ai](https://claude.ai) as a custom remote MCP connector.

1. **Wake the server (cold start):** Open `https://tropmol-mcp.onrender.com/health` in your browser and wait for `"status": "ok"` (typically 50–60 seconds after inactivity) so tool discovery does not time out.
2. **Open Connectors:** In Claude, go to **Customize → Connectors** (or click **`+`** in the chat bar → **Connectors → Manage connectors**). *On Team and Enterprise plans, an organization Owner must first add the connector under **Organization settings → Connectors**.*
3. **Add the custom connector:** Click **Add** (or **`+ Add`**) → **Add custom connector** *(if asked for the connector type, select **Web**)*.
4. **Configure the server fields:**
   * **Remote MCP server URL:** `https://tropmol-mcp.onrender.com/mcp` (then click **Continue**)
   * **Name:** `TropMol`
   * **Sign-in method / Authentication:** `No sign-in` (or `No sign in`)
5. **Save and connect:** Click **Add** (and **Connect**, if prompted).

#### Usage

* **Per-chat toggle:** In any conversation, click the **`+`** button at the lower left of the prompt box (or type `/`), hover over **Connectors**, and toggle **TropMol** on.
* **Tool invocation:** Ask in natural language and approve tool execution when prompted. Mentioning **TropMol**, **Caipora**, or **Boitatá** ensures Claude calls the hosted server (`predict_molecule`, `predict_batch`, `explain_molecule`, `standardize_molecule`, or `get_tropmol_info`).
* **Inactivity timeout:** If the Render free-tier instance has spun down, the first tool call may take ~50–60 seconds or time out; retry the request once the server wakes up.

#### Example Prompt

> `Use TropMol to predict the potency of donepezil against AChE (boitata module) and compute SHAP explainability for the top 5 descriptors.`

---
## Command Line
### Option 1: Gemini CLI (Terminal — Windows, macOS, or Linux)

1. **Install Node.js (LTS):** Download it from [nodejs.org](https://nodejs.org) (or, on Windows, run `winget install OpenJS.NodeJS.LTS` in PowerShell and reopen the terminal).
2. **Install the Gemini CLI:**
   ```bash
   npm install -g @google/gemini-cli
   ```
   *(On Windows PowerShell, if `.ps1` script execution is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned -Force` first.)*
3. **Register the TropMol MCP server:**
   ```bash
   gemini mcp add -s user --transport http tropmol [https://tropmol-mcp.onrender.com/mcp](https://tropmol-mcp.onrender.com/mcp)
   ```
4. **Create a working directory and launch the CLI:**
   ```bash
   mkdir tropmol-mcp-test && cd tropmol-mcp-test
   gemini
   ```
5. **Trust the folder and authenticate:**
   * Select **Trust folder** so the CLI enables MCP servers inside this directory.
   * On the authentication prompt, select **Use Gemini API Key** and paste a key generated from [Google AI Studio](https://aistudio.google.com/apikey).
6. **Verify the connection:** Inside the chat prompt, run `/mcp` and confirm that `tropmol` is connected with all 5 tools listed.

---

### Option 2: VS Code (GitHub Copilot Agent Mode) or Cursor

1. In VS Code, create `.vscode/mcp.json` in your workspace (or press `Ctrl + Shift + P` → **MCP: Add Server** → **HTTP** and enter `https://tropmol-mcp.onrender.com/mcp`):
   ```json
   {
     "servers": {
       "tropmol": {
         "type": "http",
         "url": "[https://tropmol-mcp.onrender.com/mcp](https://tropmol-mcp.onrender.com/mcp)"
       }
     }
   }
   ```
2. Click **Start** above the server block in the editor (if displayed) to initialize the connection.
3. Open **Copilot Chat** (`Ctrl + Alt + I`), switch the mode selector to **Agent**, and check the **Tools** icon to ensure the 5 `tropmol` tools are enabled.

---

### Example Query

Send the following prompt in either client and approve tool execution when prompted:

> `Use the TropMol MCP server to predict the potency of donepezil against AChE (boitata module) and compute SHAP explainability for the top 5 descriptors.`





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
