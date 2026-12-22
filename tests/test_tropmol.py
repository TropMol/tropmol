"""Unit and integration tests for the TropMol v2.0 package."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import urllib.error
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from rdkit import DataStructs
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

from tropmol import (
    ARTIFACT_REGISTRY,
    ArtifactSpec,
    Boitata,
    Caipora,
    PredictionResult,
    __version__,
    compute_sha256,
    download_artifact,
    load_module,
    register_artifact,
    standardize_smiles,
    verify_sha256,
)
from tropmol.cli import main as cli_main
from tropmol.constants import (
    AD_STATUS_OUT,
    AD_STATUS_RELIABLE,
    EXCLUDED_RDKIT_DESCRIPTORS,
    EXPECTED_SCHEMA_VERSION,
)


class _FakeHTTPResponse:
    """Mock HTTP response for testing downloads and mirror fallback offline."""

    def __init__(self, payload: bytes) -> None:
        self._stream = BytesIO(payload)
        self.headers = {"Content-Length": str(len(payload))}

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stream.close()


def _build_synthetic_artifact(module_name: str, out_path: Path) -> list[str]:
    """Creates a synthetic .joblib artifact matching the train_production_v2.py schema."""
    smiles_pool = [
        "Cc1ccccc1",
        "CCc1ccccc1",
        "COc1ccccc1",
        "Clc1ccccc1",
        "Fc1ccccc1",
        "c1ccc2ccccc2c1",
        "Nc1c2c(nc3ccccc13)CCCC2",
        "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2",
        "CNC(=O)c1ccccc1Sc1ccc2c(c1)ncn2C",
        "O=C(O)c1ccccc1O",
        "CC(=O)Oc1ccccc1C(=O)O",
        "c1ccc([Se]c2ccccc2)cc1",
        "O=C(O)c1ccc([As](=O)(O)O)cc1",
        "CC1=CC=C(C=C1)C(=O)Nc2cccnc2",
        "CCN(CC)CCOC(=O)c1ccc(N)cc1",
        "CN1CCC[C@H]1c2cccnc2",
        "O=c1[nH]c2ccccc2n1CCC1CCN(Cc2ccccc2)CC1",
        "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1",
        "COc1ccc(C=O)cc1O",
        "O=C(Nc1ccccc1)c1ccncc1",
    ]
    std_list = [standardize_smiles(s) for s in smiles_pool]
    canonical_smiles = [s.canonical_smiles for s in std_list if s.canonical_smiles]
    mols = [s.mol for s in std_list if s.mol is not None]

    rng = np.random.default_rng(42)
    y = rng.uniform(4.5, 9.0, size=len(mols))

    desc_list = [
        (name, fn)
        for name, fn in Descriptors.descList
        if name not in EXCLUDED_RDKIT_DESCRIPTORS
    ]
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    n = len(mols)
    x_rd = np.empty((n, len(desc_list)), dtype=np.float32)
    x_ec = np.zeros((n, 2048), dtype=np.uint8)
    x_av = np.zeros((n, 1024), dtype=np.uint8)
    x_mc = np.zeros((n, 167), dtype=np.uint8)

    for i, mol in enumerate(mols):
        for j, (_, fn) in enumerate(desc_list):
            x_rd[i, j] = float(fn(mol))
        DataStructs.ConvertToNumpyArray(mgen.GetFingerprint(mol), x_ec[i])
        DataStructs.ConvertToNumpyArray(pyAvalonTools.GetAvalonFP(mol, nBits=1024), x_av[i])
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), x_mc[i])

    v_mask = np.std(x_rd, axis=0) > 0
    rd_indices = np.where(v_mask)[0][:20]
    rd_names = [desc_list[i][0] for i in rd_indices]
    e_bits = np.where(x_ec.std(axis=0) > 0)[0].astype(np.int32)
    a_bits = np.where(x_av.std(axis=0) > 0)[0].astype(np.int32)
    m_bits = np.where(x_mc.std(axis=0) > 0)[0].astype(np.int32)

    x_full = np.hstack(
        [
            x_rd[:, rd_indices].astype(np.float32),
            x_ec[:, e_bits].astype(np.float32),
            x_av[:, a_bits].astype(np.float32),
            x_mc[:, m_bits].astype(np.float32),
        ]
    )
    n_rd = len(rd_names)
    feat_names = (
        rd_names
        + [f"ECFP4_{i}" for i in e_bits]
        + [f"Avalon_{i}" for i in a_bits]
        + [f"MACCS_{i}" for i in m_bits]
    )
    block_slices = {
        "RDKit_2D": (0, n_rd),
        "ECFP4": (n_rd, n_rd + len(e_bits)),
        "Avalon": (n_rd + len(e_bits), n_rd + len(e_bits) + len(a_bits)),
        "MACCS": (n_rd + len(e_bits) + len(a_bits), len(feat_names)),
    }

    hgb = HistGradientBoostingRegressor(max_iter=15, min_samples_leaf=2, random_state=42)
    hgb.fit(x_full, y)

    scaler = StandardScaler()
    x_s = x_full.copy()
    x_s[:, :n_rd] = np.clip(scaler.fit_transform(x_s[:, :n_rd]), -10.0, 10.0)
    gamma = float(1.0 / (x_s.shape[1] * float(x_s.var()))) * 1.5
    k_mat = np.exp(-gamma * pairwise_distances(x_s, x_s, metric="sqeuclidean"))
    svr = SVR(kernel="precomputed", C=3.0, epsilon=0.10).fit(k_mat, y)

    sv_idx = svr.support_
    sv_fp_csr = sparse.csr_matrix((x_full[sv_idx, n_rd:] > 0.5).astype(np.uint8))
    svr_bundle = {
        "type": "rbf_sparse_sv",
        "C": 3.0,
        "epsilon": 0.10,
        "gamma_mult": 1.5,
        "gamma": gamma,
        "n_rdkit": n_rd,
        "scaler_rdkit": scaler,
        "clip_bounds": (-10.0, 10.0),
        "sv_rdkit_scaled": x_s[sv_idx, :n_rd].astype(np.float32),
        "sv_fp_csr": sv_fp_csr,
        "sv_fp_norm2": np.asarray(sv_fp_csr.sum(axis=1)).ravel().astype(np.float32),
        "dual_coef": svr.dual_coef_.ravel().astype(np.float64),
        "intercept": float(svr.intercept_[0]),
        "n_support_vectors": int(len(sv_idx)),
    }

    # Intentionally include the legacy v2.0.0 artifact label to verify English normalization
    label_map = {
        "caipora": ("TropMol-Caipora (Cruzaína)", "Cruzain (Trypanosoma cruzi)"),
        "boitata": ("TropMol-Boitatá (AChE)", "Acetylcholinesterase (AChE)"),
    }
    label, target = label_map.get(
        module_name,
        (f"TropMol-{module_name}", f"Custom target ({module_name})"),
    )

    artifact = {
        "schema_version": EXPECTED_SCHEMA_VERSION,
        "module": module_name,
        "label": label,
        "target_name": target,
        "created_utc": "2026-12-19T00:00:00+00:00",
        "training_summary": {"n_molecules": n, "n_features_total": len(feat_names)},
        "feature_spec": {
            "excluded_rdkit_cols": sorted(list(EXCLUDED_RDKIT_DESCRIPTORS)),
            "rdkit_desc_names": rd_names,
            "ecfp4_radius": 2,
            "ecfp4_nbits": 2048,
            "ecfp4_active_bits": e_bits,
            "avalon_nbits": 1024,
            "avalon_active_bits": a_bits,
            "maccs_active_bits": m_bits,
            "feature_names": feat_names,
            "block_slices": block_slices,
        },
        "models": {
            "hgb": hgb,
            "svr": svr_bundle,
            "consensus_weights": {"hgb": 0.5, "svr": 0.5},
        },
        "applicability_domain": {
            "metric": "MaxTanimoto_ECFP4_2048",
            "thresholds": {
                "out_of_ad_lt": 0.35,
                "moderate_ad_lt": 0.50,
                "reliable_ad_ge": 0.50,
            },
            "ref_ecfp4_packed": np.packbits(x_ec, axis=1),
            "ref_ecfp4_popcnt": x_ec.sum(axis=1).astype(np.uint16),
            "ref_smiles": canonical_smiles,
            "ref_pIC50": y.astype(np.float32),
        },
        "conformal": {
            "sigma_formula": "|HGB - SVR| + 0.5 * (1 - MaxTanimoto) + 0.15",
            "sigma_c_tanimoto": 0.5,
            "sigma_c_floor": 0.15,
            "default_profile": "oof_kfold",
            "profiles": {
                "oof_kfold": {
                    "adaptive_q": {"80%": 1.35, "90%": 1.90, "95%": 2.45},
                    "standard_q": {"80%": 0.70, "90%": 1.00, "95%": 1.30},
                },
                "oof_scaffold": {
                    "adaptive_q": {"80%": 1.50, "90%": 2.15, "95%": 2.80},
                    "standard_q": {"80%": 0.85, "90%": 1.15, "95%": 1.50},
                },
            },
        },
        "stage5_validation_reference": {"stratified_test_R2": 0.767},
    }
    joblib.dump(artifact, out_path, compress=3)
    return canonical_smiles


class TestTropMolPackage(unittest.TestCase):
    """Tests standardization, inference, AD, conformal, downloads, extensibility, and CLI."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls._tmpdir.name)
        cls.caipora_path = cls.tmp_path / "caipora_v2.joblib"
        cls.boitata_path = cls.tmp_path / "boitata_v2.joblib"
        cls.custom_path = cls.tmp_path / "fogo_fatuo_v2.joblib"
        cls.ref_smiles = _build_synthetic_artifact("caipora", cls.caipora_path)
        _build_synthetic_artifact("boitata", cls.boitata_path)
        _build_synthetic_artifact("fogo_fatuo", cls.custom_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_version_and_standardization(self) -> None:
        self.assertEqual(__version__, "2.0.2")

        res_salt = standardize_smiles("CN1CCC[C@H]1c2cccnc2.Cl")
        res_clean = standardize_smiles("CN1CCCC1c2cccnc2")
        self.assertTrue(res_salt.is_valid)
        self.assertEqual(res_salt.canonical_smiles, res_clean.canonical_smiles)

        res_se = standardize_smiles("c1ccc([Se]c2ccccc2)cc1")
        self.assertTrue(res_se.is_valid)
        self.assertEqual(res_se.exotic_elements, ("Se",))

        res_bad = standardize_smiles("INVALID_SMILES_123")
        self.assertFalse(res_bad.is_valid)
        self.assertIsNotNone(res_bad.error)

    def test_caipora_predict_report_and_ad_warning_label(self) -> None:
        model = Caipora(model_path=self.caipora_path)
        self.assertEqual(model.label, "TropMol-Caipora")

        res_in = model.predict(self.ref_smiles[0])
        self.assertIsInstance(res_in, PredictionResult)
        self.assertTrue(res_in.is_valid)
        self.assertEqual(res_in.module, "caipora")
        self.assertEqual(res_in.ad_status, AD_STATUS_RELIABLE)
        self.assertTrue(res_in.inside_ad)
        self.assertGreaterEqual(res_in.max_tanimoto or 0.0, 0.999)

        report = model.format_report(res_in)
        self.assertIn("Predicted pIC50", report)
        self.assertIn("Nearest analog", report)
        self.assertNotIn("Cruzaína", report)

        res_out = model.predict("CCCCCCCCCCCCCCCCCCCC(=O)O")
        self.assertTrue(res_out.is_valid)
        self.assertEqual(res_out.ad_status, AD_STATUS_OUT)
        self.assertFalse(res_out.inside_ad)
        warning_text = " ".join(res_out.warnings)
        self.assertIn("Caipora", warning_text)
        self.assertIn("OUTSIDE", warning_text)
        self.assertNotIn("Boitatá", warning_text)

    def test_conformal_profiles_and_exotic_elements(self) -> None:
        model = Caipora(model_path=self.caipora_path)
        res_kf = model.predict("c1ccc([Se]c2ccccc2)cc1", conformal_profile="oof_kfold")
        res_sc = model.predict("c1ccc([Se]c2ccccc2)cc1", conformal_profile="oof_scaffold")
        self.assertTrue(res_kf.is_valid)
        self.assertEqual(res_kf.exotic_elements, ("Se",))
        self.assertGreater(res_sc.conformal_half_width, res_kf.conformal_half_width)

    def test_wrong_module_artifact_raises(self) -> None:
        with self.assertRaises(ValueError):
            Boitata(model_path=self.caipora_path)

    def test_batch_csv_and_invalid_row_handling(self) -> None:
        model = Boitata(model_path=self.boitata_path)
        in_csv = self.tmp_path / "batch_in.csv"
        out_csv = self.tmp_path / "batch_out.csv"

        pd.DataFrame(
            {
                "mol_id": ["M1", "M2", "M3"],
                "smiles": [self.ref_smiles[1], "NOT_A_MOLECULE", "c1ccc([Se]c2ccccc2)cc1"],
            }
        ).to_csv(in_csv, index=False)

        df_res = model.predict_csv(in_csv, output_csv=out_csv)
        self.assertTrue(out_csv.is_file())
        self.assertEqual(len(df_res), 3)
        self.assertTrue(bool(df_res.loc[0, "is_valid"]))
        self.assertFalse(bool(df_res.loc[1, "is_valid"]))
        self.assertTrue(bool(df_res.loc[2, "is_valid"]))

    def test_github_to_zenodo_fallback_and_sha256(self) -> None:
        payload = self.caipora_path.read_bytes()
        expected_hash = compute_sha256(self.caipora_path)
        self.assertTrue(verify_sha256(self.caipora_path, expected_hash))

        test_spec = ArtifactSpec(
            module="caipora_mirror_test",
            filename="caipora_mirror_test.joblib",
            version="2.0.0",
            github_url="https://github.com/org/tropmol/releases/download/v2.0.0/m.joblib",
            zenodo_url="https://zenodo.org/records/123456/files/m.joblib?download=1",
            sha256=expected_hash,
        )
        register_artifact(test_spec, overwrite=True)

        def _fake_urlopen(req, timeout=60.0):
            if "github.com" in req.full_url:
                raise urllib.error.URLError("Simulated GitHub outage")
            return _FakeHTTPResponse(payload)

        cache_sub = self.tmp_path / "dl_cache"
        try:
            with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                saved = download_artifact(
                    "caipora_mirror_test",
                    cache_dir=cache_sub,
                    quiet=True,
                )
            self.assertTrue(saved.is_file())
            self.assertTrue(verify_sha256(saved, expected_hash))

            # Verify rejection on corrupted checksum
            bad_spec = ArtifactSpec(
                module="caipora_bad_sha",
                filename="bad.joblib",
                version="2.0.0",
                github_url="https://github.com/org/tropmol/releases/download/v2.0.0/b.joblib",
                sha256="0" * 64,
            )
            register_artifact(bad_spec, overwrite=True)
            with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(payload)):
                with self.assertRaises(RuntimeError):
                    download_artifact("caipora_bad_sha", cache_dir=cache_sub, quiet=True)
            self.assertFalse((cache_sub / "bad.joblib").exists())
        finally:
            ARTIFACT_REGISTRY.pop("caipora_mirror_test", None)
            ARTIFACT_REGISTRY.pop("caipora_bad_sha", None)

    def test_register_and_load_new_module(self) -> None:
        spec = ArtifactSpec(
            module="fogo_fatuo",
            filename="fogo_fatuo_v2.joblib",
            version="2.1.0",
            description="Synthetic phenotypic module for extensibility testing.",
        )
        register_artifact(spec, overwrite=True)
        try:
            with patch.dict(os.environ, {"TROPMOL_MODELS_DIR": str(self.tmp_path)}):
                mdl = load_module("fogo_fatuo", auto_download=False)
                res = mdl.predict(self.ref_smiles[0])
                self.assertTrue(res.is_valid)
                self.assertEqual(res.module, "fogo_fatuo")
        finally:
            ARTIFACT_REGISTRY.pop("fogo_fatuo", None)

    def test_cli_predict_info_list_and_sha256(self) -> None:
        buf = StringIO()
        with patch("sys.stdout", buf):
            code = cli_main(
                [
                    "predict",
                    "--module",
                    "caipora",
                    "--model-path",
                    str(self.caipora_path),
                    "--smiles",
                    self.ref_smiles[0],
                    "--json",
                ]
            )
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(buf.getvalue())["is_valid"])

        buf_list = StringIO()
        with patch("sys.stdout", buf_list):
            self.assertEqual(cli_main(["list"]), 0)
        listed = [item["module"] for item in json.loads(buf_list.getvalue())]
        self.assertIn("caipora", listed)
        self.assertIn("boitata", listed)

        buf_sha = StringIO()
        with patch("sys.stdout", buf_sha):
            self.assertEqual(cli_main(["sha256", str(self.caipora_path)]), 0)
        self.assertIn(compute_sha256(self.caipora_path), buf_sha.getvalue())

    def test_official_registry_defaults(self) -> None:
        for mod_name in ("caipora", "boitata"):
            spec = ARTIFACT_REGISTRY[mod_name]
            self.assertIsNotNone(spec.sha256)
            self.assertEqual(len(spec.sha256 or ""), 64)
            expected_prefix = "https://github.com/TropMol/tropmol/releases/download/v2.0.0/"
            self.assertTrue((spec.github_url or "").startswith(expected_prefix))
            mirrors = dict(spec.mirror_urls())
            self.assertIn("GitHub Releases", mirrors)
            self.assertIn("Zenodo", mirrors)
            self.assertTrue(mirrors["Zenodo"].startswith("https://zenodo.org/records/25538989/files/"))


if __name__ == "__main__":
    unittest.main()
