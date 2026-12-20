# -*- coding: utf-8 -*-
"""
TropMol v2.0 — Etapa 6 (Parte 1): Treinamento de Produção (100% da Base)
e Serialização dos Artefatos (.joblib)

Treina e serializa os modelos definitivos de produção para:
  - TropMol-Caipora (Cruzaína / Trypanosoma cruzi) -> caipora_v2.joblib
  - TropMol-Boitatá (Acetilcolinesterase / AChE)   -> boitata_v2.joblib

Características técnicas da v2.0:
  1. Representação Híbrido Completo (100% da base, sem fillna(0), preservando As/Fe/Se):
     RDKit 2D (204 descritores sem Gasteiger/BCUT2D e com AvgIpc; filtro |r| <= 0.70)
     + Morgan ECFP4 (2048 bits) + Avalon (1024 bits) + MACCS (167 bits).
  2. Consenso 0.5 * HistGradientBoostingRegressor + 0.5 * SVR (RBF, escala apenas no bloco RDKit 2D).
  3. Serialização compacta e portátil (dicionário puro sem classes customizadas):
     - SVR salvo como vetores de suporte esparsos (CSR uint8 + bloco RDKit float32) -> ~2x menor e ~10x mais rápido.
     - Domínio de Aplicabilidade (ECFP4 2048b) salvo via np.packbits (uint8) -> idêntico ao RDKit (erro 0.0)
       e imune a quebras de versão do RDKit, incluindo SMILES e pIC50 do vizinho mais próximo.
  4. Calibração Conformal Adaptativa via Out-of-Fold (5-fold) sobre 100% da base (sem desperdiçar dados):
     sigma = |HGB - SVR| + 0.5 * (1 - MaxTanimoto) + 0.15
     Gera quantis para 80%, 90% e 95% de cobertura nos perfis 'oof_kfold' (padrão) e 'oof_scaffold' (conservador).
  5. Checkpoints granulares no Google Drive (por fold) + reaproveitamento do cache de features da Etapa 5
     + autoteste automático de integridade após recarregar o .joblib do disco.

Requisitos no Google Colab:
  !pip install -q rdkit
"""

import gc
import os
import sys
import json
import time
import platform
import warnings
from datetime import datetime, timezone

warnings.filterwarnings('ignore')

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
from scipy.stats import pearsonr
from joblib import Parallel, delayed

import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, pairwise_distances

import rdkit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from rdkit.Avalon import pyAvalonTools

RDLogger.DisableLog('rdApp.*')


# ==============================================================================
# 1. CONFIGURAÇÃO CENTRAL (COLAB / GOOGLE DRIVE OU LOCAL)
# ==============================================================================
MODULES_TO_BUILD       = ['caipora', 'boitata']   # Altere para ['caipora'] ou ['boitata'] se desejar rodar separado
CALIBRATE_SCAFFOLD_OOF = True                     # True: calibra também perfil conservador (GroupKFold por scaffold)
N_OOF_FOLDS            = 5
CORR_CUT               = 0.70
CONFORMAL_ALPHAS       = [0.20, 0.10, 0.05]       # Coberturas nominais: 80%, 90%, 95%
JOBLIB_COMPRESS        = 3                        # zlib nível 3: ótimo equilíbrio entre tamanho e velocidade de carga

# Detecta automaticamente se está no Google Colab com Drive montado ou em ambiente local
DRIVE_BASE = '/content/drive/MyDrive/TropMol/boitata_caipora'
BASE_DIR   = DRIVE_BASE if os.path.isdir(DRIVE_BASE) else '.'

OUT_DIR    = os.path.join(BASE_DIR, 'tropmol_v2_production_models')
CKPT_DIR   = os.path.join(OUT_DIR, 'checkpoints_prod')
CACHE_DIRS = [
    os.path.join(BASE_DIR, 'tropmol_v2_stage5_outputs', 'cache'),
    os.path.join(OUT_DIR, 'cache'),
]

MODULE_CONFIGS = {
    'caipora': {
        'label': 'TropMol-Caipora (Cruzaína)',
        'target_name': 'Cruzain (Trypanosoma cruzi)',
        'artifact_filename': 'caipora_v2.joblib',
        'csv_candidates': [
            os.path.join(BASE_DIR, 'ChagasDB_v2_splits_colab.csv'),
            os.path.join(BASE_DIR, 'ChagasDB_v2_curated.csv'),
            'ChagasDB_v2_splits_colab.csv',
            'ChagasDB_v2_curated.csv',
            'ChagasDB_v2_splits.csv',
        ],
        'cache_name': 'cache_caipora_stage5_feats.npz',
        'hgb_params': dict(
            max_iter=500, learning_rate=0.03, max_leaf_nodes=63,
            min_samples_leaf=20, l2_regularization=5.0, max_features=0.20,
            early_stopping=False, random_state=42
        ),
        'svr_C': 3.0,
        'svr_gamma_mult': 1.5,
        'svr_eps': 0.10,
        'stage5_reference': {
            'stratified_test_R2': 0.7673, 'stratified_test_RMSE': 0.5202, 'stratified_inAD_R2': 0.7901,
            'scaffold_test_R2':   0.7501, 'scaffold_test_RMSE':   0.5495, 'scaffold_inAD_R2':   0.7860,
            'yscrambling_cRp2_strat': 0.7666, 'yscrambling_cRp2_scaf': 0.7480,
        },
    },
    'boitata': {
        'label': 'TropMol-Boitatá (AChE)',
        'target_name': 'Acetylcholinesterase (AChE)',
        'artifact_filename': 'boitata_v2.joblib',
        'csv_candidates': [
            os.path.join(BASE_DIR, 'blendDB_v2_splits_colab.csv'),
            os.path.join(BASE_DIR, 'blendDB_v2_curated.csv'),
            'blendDB_v2_splits_colab.csv',
            'blendDB_v2_curated.csv',
            'blendDB_v2_splits.csv',
        ],
        'cache_name': 'cache_boitata_stage5_feats.npz',
        'hgb_params': dict(
            max_iter=500, learning_rate=0.03, max_leaf_nodes=63,
            min_samples_leaf=20, l2_regularization=5.0, max_features=0.20,
            early_stopping=False, random_state=42
        ),
        'svr_C': 5.0,
        'svr_gamma_mult': 1.5,
        'svr_eps': 0.10,
        'stage5_reference': {
            'stratified_test_R2': 0.7667, 'stratified_test_RMSE': 0.6664, 'stratified_inAD_R2': 0.7784,
            'scaffold_test_R2':   0.5771, 'scaffold_test_RMSE':   0.9180, 'scaffold_inAD_R2':   0.6269,
            'yscrambling_cRp2_strat': 0.7674, 'yscrambling_cRp2_scaf': 0.5801,
        },
    },
}

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(CACHE_DIRS[-1], exist_ok=True)


# ==============================================================================
# 2. EXTRAÇÃO DE DESCRITORES E FINGERPRINTS (PARALELA + CACHE REAPROVEITADO)
# ==============================================================================
GAST_COLS = frozenset({
    'MaxPartialCharge', 'MinPartialCharge', 'MaxAbsPartialCharge', 'MinAbsPartialCharge',
    'BCUT2D_MWHI', 'BCUT2D_MWLOW', 'BCUT2D_CHGHI', 'BCUT2D_CHGLO',
    'BCUT2D_LOGPHI', 'BCUT2D_LOGPLOW', 'BCUT2D_MRHI', 'BCUT2D_MRLOW'
})
EXCLUDED_RDKIT_COLS = frozenset(GAST_COLS | {'Ipc'})
DESC_NAMES = np.array([n for n, _ in Descriptors.descList if n not in EXCLUDED_RDKIT_COLS])

POPCNT_LUT = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint16)


def _featurize_chunk(smiles_chunk, excluded_cols):
    from rdkit import Chem as _Chem, DataStructs as _DS, RDLogger as _RDL
    from rdkit.Chem import Descriptors as _Desc, MACCSkeys as _MACCS, rdFingerprintGenerator as _FPG
    from rdkit.Avalon import pyAvalonTools as _Avalon

    _RDL.DisableLog('rdApp.*')
    desc_funcs = [fn for n, fn in _Desc.descList if n not in excluded_cols]
    mgen = _FPG.GetMorganGenerator(radius=2, fpSize=2048)

    n = len(smiles_chunk)
    Xr = np.empty((n, len(desc_funcs)), dtype=np.float32)
    Xe = np.zeros((n, 2048), dtype=np.uint8)
    Xa = np.zeros((n, 1024), dtype=np.uint8)
    Xm = np.zeros((n, 167), dtype=np.uint8)

    for i, s in enumerate(smiles_chunk):
        m = _Chem.MolFromSmiles(s)
        if m is None:
            raise ValueError(f"SMILES inválido na base curada: {s}")
        for j, fn in enumerate(desc_funcs):
            Xr[i, j] = fn(m)
        _DS.ConvertToNumpyArray(mgen.GetFingerprint(m), Xe[i])
        _DS.ConvertToNumpyArray(_Avalon.GetAvalonFP(m, nBits=1024), Xa[i])
        _DS.ConvertToNumpyArray(_MACCS.GenMACCSKeys(m), Xm[i])
    return Xr, Xe, Xa, Xm


def load_or_extract_features(df, cache_name):
    for cdir in CACHE_DIRS:
        cpath = os.path.join(cdir, cache_name)
        if os.path.exists(cpath):
            z = np.load(cpath, allow_pickle=True)
            if len(z['X_rdkit']) == len(df) and z['X_rdkit'].shape[1] == len(DESC_NAMES):
                print(f"  [Cache] Reaproveitado {cpath} | shape={z['X_rdkit'].shape}")
                return z['X_rdkit'], z['X_ecfp'], z['X_avalon'], z['X_maccs']

    t0 = time.time()
    n_chunks = min(16, max(1, len(df) // 100))
    chunks = [list(c) for c in np.array_split(df['smiles'].values, n_chunks) if len(c) > 0]
    parts = Parallel(n_jobs=-1)(delayed(_featurize_chunk)(c, set(EXCLUDED_RDKIT_COLS)) for c in chunks)
    X_rdkit = np.vstack([p[0] for p in parts])
    X_ecfp  = np.vstack([p[1] for p in parts])
    X_aval  = np.vstack([p[2] for p in parts])
    X_maccs = np.vstack([p[3] for p in parts])

    if np.isnan(X_rdkit).any() or np.isinf(X_rdkit).any():
        raise RuntimeError("NaN ou Inf detectado em X_rdkit após exclusão das colunas Gasteiger/Ipc!")

    save_path = os.path.join(CACHE_DIRS[-1], cache_name)
    np.savez_compressed(save_path, X_rdkit=X_rdkit, X_ecfp=X_ecfp, X_avalon=X_aval, X_maccs=X_maccs)
    print(f"  [Extração] {len(df)} moléculas processadas em {time.time()-t0:.1f}s | NaN=0 | salvo em {save_path}")
    return X_rdkit, X_ecfp, X_aval, X_maccs


def fit_feature_masks(X_rdkit, X_ecfp, X_aval, X_maccs, idx, corr_cut=0.70):
    """Ajusta filtros (variância > 0 e |r| <= corr_cut) estritamente sobre `idx`."""
    Xr = X_rdkit[idx]
    v_mask = (np.std(Xr, axis=0) > 0)
    Xr_v = Xr[:, v_mask]
    rd_names_v = DESC_NAMES[v_mask]

    corr = np.nan_to_num(np.abs(np.corrcoef(Xr_v, rowvar=False)), nan=0.0)
    keep_c = ~np.any(np.triu(corr, k=1) > corr_cut, axis=0)
    rd_keep_names = rd_names_v[keep_c].tolist()

    e_mask = (X_ecfp[idx].std(axis=0) > 0)
    a_mask = (X_aval[idx].std(axis=0) > 0)
    m_mask = (X_maccs[idx].std(axis=0) > 0)

    e_bits = np.where(e_mask)[0].astype(np.int32)
    a_bits = np.where(a_mask)[0].astype(np.int32)
    m_bits = np.where(m_mask)[0].astype(np.int32)

    feat_names = (
        rd_keep_names
        + [f'ECFP4_{i}' for i in e_bits]
        + [f'Avalon_{i}' for i in a_bits]
        + [f'MACCS_{i}' for i in m_bits]
    )
    n_rd, n_e, n_a, n_m = len(rd_keep_names), len(e_bits), len(a_bits), len(m_bits)
    block_slices = {
        'RDKit_2D': (0, n_rd),
        'ECFP4':    (n_rd, n_rd + n_e),
        'Avalon':   (n_rd + n_e, n_rd + n_e + n_a),
        'MACCS':    (n_rd + n_e + n_a, n_rd + n_e + n_a + n_m),
    }

    return {
        'v_mask': v_mask, 'keep_c': keep_c,
        'e_mask': e_mask, 'a_mask': a_mask, 'm_mask': m_mask,
        'rd_keep_names': rd_keep_names,
        'e_bits': e_bits, 'a_bits': a_bits, 'm_bits': m_bits,
        'feat_names': feat_names, 'block_slices': block_slices,
        'n_rd': n_rd,
    }


def assemble_matrix(X_rdkit, X_ecfp, X_aval, X_maccs, idx, masks):
    xr = X_rdkit[idx][:, masks['v_mask']][:, masks['keep_c']].astype(np.float32)
    xe = X_ecfp[idx][:, masks['e_mask']].astype(np.float32)
    xa = X_aval[idx][:, masks['a_mask']].astype(np.float32)
    xm = X_maccs[idx][:, masks['m_mask']].astype(np.float32)
    return np.hstack([xr, xe, xa, xm])


# ==============================================================================
# 3. FUNÇÕES DE TREINO, SVR ESPARSO COMPACTO E TANIMOTO PACKBITS
# ==============================================================================
def fit_svr_compact(X_tr, y_tr, n_rd, svr_C, svr_gamma_mult, svr_eps):
    """
    Treina SVR(kernel='precomputed') via BLAS (muito mais rápido) e extrai
    apenas os vetores de suporte em formato compacto (bloco RDKit float32 +
    fingerprints binários em scipy.sparse.csr_matrix uint8).
    """
    scaler_rd = StandardScaler()
    X_tr_s = X_tr.copy()
    X_tr_s[:, :n_rd] = np.clip(scaler_rd.fit_transform(X_tr_s[:, :n_rd]), -10.0, 10.0)
    gamma = float((1.0 / (X_tr_s.shape[1] * float(X_tr_s.var()))) * svr_gamma_mult)

    D2_tr = pairwise_distances(X_tr_s, X_tr_s, metric='sqeuclidean', n_jobs=-1).astype(np.float32)
    K_tr = np.exp(np.float64(-gamma) * D2_tr)
    del D2_tr

    svr = SVR(kernel='precomputed', C=svr_C, epsilon=svr_eps)
    svr.fit(K_tr, y_tr)
    del K_tr
    gc.collect()

    sv_idx = svr.support_
    dual_coef = svr.dual_coef_.ravel().astype(np.float64)
    intercept = float(svr.intercept_[0])

    sv_rd = X_tr_s[sv_idx, :n_rd].astype(np.float32)
    sv_fp_bin = (X_tr[sv_idx, n_rd:] > 0.5).astype(np.uint8)
    sv_fp_csr = sparse.csr_matrix(sv_fp_bin)
    sv_fp_norm2 = np.asarray(sv_fp_csr.sum(axis=1)).ravel().astype(np.float32)

    del X_tr_s, sv_fp_bin
    gc.collect()

    return {
        'type': 'rbf_sparse_sv',
        'C': float(svr_C),
        'epsilon': float(svr_eps),
        'gamma_mult': float(svr_gamma_mult),
        'gamma': gamma,
        'n_rdkit': int(n_rd),
        'scaler_rdkit': scaler_rd,
        'clip_bounds': (-10.0, 10.0),
        'sv_rdkit_scaled': sv_rd,
        'sv_fp_csr': sv_fp_csr,
        'sv_fp_norm2': sv_fp_norm2,
        'dual_coef': dual_coef,
        'intercept': intercept,
        'n_support_vectors': int(len(sv_idx)),
    }


def predict_svr_compact(svr_bundle, X_query):
    """Inferência rápida de SVR RBF diretamente a partir dos vetores de suporte esparsos."""
    n_rd = svr_bundle['n_rdkit']
    lo, hi = svr_bundle['clip_bounds']
    q_rd = np.clip(svr_bundle['scaler_rdkit'].transform(X_query[:, :n_rd]), lo, hi).astype(np.float32)
    q_fp = X_query[:, n_rd:].astype(np.float32)

    D2_rd = pairwise_distances(q_rd, svr_bundle['sv_rdkit_scaled'], metric='sqeuclidean')
    q_fp_norm2 = np.sum(q_fp, axis=1).astype(np.float32)  # entradas binárias 0/1 -> soma == norma^2
    dot_fp = q_fp @ svr_bundle['sv_fp_csr'].T             # dense @ sparse -> ~10x mais rápido
    D2 = np.maximum(0.0, D2_rd + q_fp_norm2[:, None] + svr_bundle['sv_fp_norm2'][None, :] - 2.0 * dot_fp)

    K_q = np.exp(-svr_bundle['gamma'] * D2.astype(np.float64))
    return (K_q @ svr_bundle['dual_coef']) + svr_bundle['intercept']


def max_tanimoto_packed(X_ecfp_query, ref_packed, ref_popcnt, return_idx=False):
    """Tanimoto máximo bit-a-bit idêntico ao RDKit (erro 0.0) usando np.packbits."""
    q_packed = np.packbits(X_ecfp_query.astype(np.uint8), axis=1)
    q_popcnt = X_ecfp_query.sum(axis=1).astype(np.float32)
    ref_pop_f = ref_popcnt.astype(np.float32)

    n_q = len(q_packed)
    max_sims = np.empty(n_q, dtype=np.float32)
    best_idx = np.empty(n_q, dtype=np.int32)

    for i in range(n_q):
        inter = POPCNT_LUT[np.bitwise_and(ref_packed, q_packed[i])].sum(axis=1).astype(np.float32)
        denom = q_popcnt[i] + ref_pop_f - inter
        sims = np.where(denom > 0.0, inter / denom, 0.0)
        bi = int(np.argmax(sims))
        best_idx[i] = bi
        max_sims[i] = float(sims[bi])

    return (max_sims, best_idx) if return_idx else max_sims


def oof_metrics_summary(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n = len(y_true)
    yb, ypb = np.mean(y_true), np.mean(y_pred)
    ccc = float(2.0 * np.sum((y_true - yb) * (y_pred - ypb)) /
                (np.sum((y_true - yb)**2) + np.sum((y_pred - ypb)**2) + n * (yb - ypb)**2))
    r_val = float(pearsonr(y_true, y_pred)[0]) if (np.std(y_true) > 0 and np.std(y_pred) > 0) else 0.0
    return {
        'Q2_OOF': round(float(r2_score(y_true, y_pred)), 4),
        'r2_pearson': round(r_val ** 2, 4),
        'CCC': round(ccc, 4),
        'RMSE': round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        'MAE': round(float(mean_absolute_error(y_true, y_pred)), 4),
    }


# ==============================================================================
# 4. CALIBRAÇÃO CONFORMAL ADAPTATIVA VIA OUT-OF-FOLD (COM CHECKPOINTS POR FOLD)
# ==============================================================================
def run_oof_conformal_calibration(
    mod_key, profile_name, splits, df, y_all, X_rdkit, X_ecfp, X_aval, X_maccs, cfg, jdir
):
    p_done = os.path.join(jdir, f'cal_{profile_name}_summary.json')
    if os.path.exists(p_done):
        with open(p_done, 'r', encoding='utf-8') as f:
            cal_obj = json.load(f)
        print(f"  [Calibração {profile_name} — PULADA (checkpoint)] Q2_OOF={cal_obj['oof_metrics']['Q2_OOF']:.4f} | "
              f"q_adp(90%)={cal_obj['adaptive_q']['90%']:.4f}")
        return cal_obj

    t0 = time.time()
    n = len(y_all)
    oof_hgb = np.zeros(n, dtype=np.float64)
    oof_svr = np.zeros(n, dtype=np.float64)
    oof_sim = np.zeros(n, dtype=np.float32)

    for f_i, (tr_idx, va_idx) in enumerate(splits, 1):
        p_fold = os.path.join(jdir, f'cal_{profile_name}_fold_{f_i}.npz')
        if os.path.exists(p_fold):
            zf = np.load(p_fold)
            ph, ps, sm = zf['p_hgb'], zf['p_svr'], zf['max_sim']
            print(f"    [{profile_name}] Fold {f_i}/{len(splits)} carregado do checkpoint.")
        else:
            tf = time.time()
            masks_f = fit_feature_masks(X_rdkit, X_ecfp, X_aval, X_maccs, tr_idx, CORR_CUT)
            Xf_tr = assemble_matrix(X_rdkit, X_ecfp, X_aval, X_maccs, tr_idx, masks_f)
            Xf_va = assemble_matrix(X_rdkit, X_ecfp, X_aval, X_maccs, va_idx, masks_f)

            hgb_f = HistGradientBoostingRegressor(**cfg['hgb_params'])
            hgb_f.fit(Xf_tr, y_all[tr_idx])
            ph = hgb_f.predict(Xf_va)

            svr_f = fit_svr_compact(Xf_tr, y_all[tr_idx], masks_f['n_rd'], cfg['svr_C'], cfg['svr_gamma_mult'], cfg['svr_eps'])
            ps = predict_svr_compact(svr_f, Xf_va)

            ref_pack = np.packbits(X_ecfp[tr_idx], axis=1)
            ref_pop  = X_ecfp[tr_idx].sum(axis=1).astype(np.uint16)
            sm = max_tanimoto_packed(X_ecfp[va_idx], ref_pack, ref_pop)

            np.savez_compressed(p_fold, p_hgb=ph, p_svr=ps, max_sim=sm)
            r2_f = r2_score(y_all[va_idx], 0.5 * ph + 0.5 * ps)
            print(f"    [{profile_name}] Fold {f_i}/{len(splits)} concluído em {time.time()-tf:.1f}s (R2={r2_f:.4f})")
            del Xf_tr, Xf_va, hgb_f, svr_f, ref_pack, ref_pop
            gc.collect()

        oof_hgb[va_idx] = ph
        oof_svr[va_idx] = ps
        oof_sim[va_idx] = sm

    oof_cons = 0.5 * oof_hgb + 0.5 * oof_svr
    oof_dis  = np.abs(oof_hgb - oof_svr)
    oof_res  = np.abs(y_all - oof_cons)
    oof_sig  = oof_dis + 0.5 * (1.0 - oof_sim) + 0.15
    norm_res = oof_res / oof_sig

    adaptive_q, standard_q, summary_widths = {}, {}, {}
    in_ad = (oof_sim >= 0.35)

    for alpha in CONFORMAL_ALPHAS:
        lbl = f'{int(round((1.0 - alpha) * 100))}%'
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
        qa = float(np.quantile(norm_res, q_level, method='higher'))
        qs = float(np.quantile(oof_res,  q_level, method='higher'))
        hw = qa * oof_sig

        adaptive_q[lbl] = round(qa, 6)
        standard_q[lbl] = round(qs, 6)
        summary_widths[lbl] = {
            'mean_half_width': round(float(np.mean(hw)), 4),
            'in_ad_mean_half_width': round(float(np.mean(hw[in_ad])), 4) if in_ad.any() else None,
            'out_ad_mean_half_width': round(float(np.mean(hw[~in_ad])), 4) if (~in_ad).any() else None,
        }

    cal_obj = {
        'profile': profile_name,
        'n_cal': int(n),
        'cv_folds': int(len(splits)),
        'oof_metrics': oof_metrics_summary(y_all, oof_cons),
        'oof_metrics_inAD': oof_metrics_summary(y_all[in_ad], oof_cons[in_ad]) if in_ad.sum() >= 5 else None,
        'in_ad_fraction': round(float(in_ad.mean()), 4),
        'adaptive_q': adaptive_q,
        'standard_q': standard_q,
        'oof_summary_widths': summary_widths,
    }
    with open(p_done, 'w', encoding='utf-8') as f:
        json.dump(cal_obj, f, indent=2)

    print(f"  [Calibração {profile_name} CONCLUÍDA em {time.time()-t0:.1f}s] Q2_OOF={cal_obj['oof_metrics']['Q2_OOF']:.4f} | "
          f"RMSE={cal_obj['oof_metrics']['RMSE']:.4f} | q_adp(90%)={adaptive_q['90%']:.4f} "
          f"(±{summary_widths['90%']['in_ad_mean_half_width']} in-AD / ±{summary_widths['90%']['out_ad_mean_half_width']} out-AD)")
    return cal_obj


# ==============================================================================
# 5. AUTOTESTE DE INTEGRIDADE DO ARTEFATO SERIALIZADO (ROUND-TRIP)
# ==============================================================================
def verify_serialized_artifact(artifact_path, df_sample, X_rd_sample, X_e_sample, X_a_sample, X_m_sample):
    art = joblib.load(artifact_path)
    fspec = art['feature_spec']
    ad    = art['applicability_domain']
    hgb   = art['models']['hgb']
    svrb  = art['models']['svr']
    conf  = art['conformal']

    # Reconstrói vetor de entrada usando EXATAMENTE o feature_spec salvo (igual ao futuro pacote tropmol)
    desc_map = {n: fn for n, fn in Descriptors.descList}
    rd_fns = [desc_map[n] for n in fspec['rdkit_desc_names']]
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=fspec['ecfp4_radius'], fpSize=fspec['ecfp4_nbits'])

    n_s = len(df_sample)
    Xr = np.empty((n_s, len(rd_fns)), dtype=np.float32)
    Xe_full = np.zeros((n_s, fspec['ecfp4_nbits']), dtype=np.uint8)
    Xa_full = np.zeros((n_s, fspec['avalon_nbits']), dtype=np.uint8)
    Xm_full = np.zeros((n_s, 167), dtype=np.uint8)

    t0 = time.time()
    for i, s in enumerate(df_sample['smiles'].values):
        m = Chem.MolFromSmiles(s)
        for j, fn in enumerate(rd_fns):
            Xr[i, j] = fn(m)
        DataStructs.ConvertToNumpyArray(mgen.GetFingerprint(m), Xe_full[i])
        DataStructs.ConvertToNumpyArray(pyAvalonTools.GetAvalonFP(m, nBits=fspec['avalon_nbits']), Xa_full[i])
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), Xm_full[i])

    Xq = np.hstack([
        Xr,
        Xe_full[:, fspec['ecfp4_active_bits']].astype(np.float32),
        Xa_full[:, fspec['avalon_active_bits']].astype(np.float32),
        Xm_full[:, fspec['maccs_active_bits']].astype(np.float32),
    ])

    p_hgb = hgb.predict(Xq)
    p_svr = predict_svr_compact(svrb, Xq)
    p_cons = 0.5 * p_hgb + 0.5 * p_svr
    dis = np.abs(p_hgb - p_svr)
    max_sim, nn_idx = max_tanimoto_packed(Xe_full, ad['ref_ecfp4_packed'], ad['ref_ecfp4_popcnt'], return_idx=True)

    q90 = conf['profiles'][conf['default_profile']]['adaptive_q']['90%']
    sigma = dis + conf['sigma_c_tanimoto'] * (1.0 - max_sim) + conf['sigma_c_floor']
    half_w90 = q90 * sigma
    latency_ms = (time.time() - t0) / n_s * 1000.0

    # Valida sanidade numérica
    assert not np.isnan(p_cons).any(), "NaN encontrado na inferência de produção!"
    assert np.all(max_sim >= 0.999), f"Esperado Tanimoto ~1.0 em amostras da própria base, obtido {max_sim}"
    assert np.all(half_w90 > 0.0), "Semi-largura conformal deve ser positiva!"

    sz_mb = os.path.getsize(artifact_path) / (1024 ** 2)
    print(f"  [Autoteste OK] Arquivo={os.path.basename(artifact_path)} ({sz_mb:.2f} MB) | "
          f"Latência={latency_ms:.1f} ms/mol | MaxSim(self)={max_sim.min():.4f} | "
          f"Ex. pred[0]={p_cons[0]:.2f} ± {half_w90[0]:.2f} (obs={df_sample['pIC50'].values[0]:.2f})")
    return sz_mb, latency_ms


# ==============================================================================
# 6. PIPELINE PRINCIPAL DE PRODUÇÃO (100% DA BASE CURADA)
# ==============================================================================
manifest = {
    'tropmol_version': '2.0.0',
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'environment': {
        'python': platform.python_version(),
        'numpy': np.__version__,
        'scipy': scipy.__version__,
        'scikit_learn': sklearn.__version__,
        'rdkit': rdkit.__version__,
        'joblib': joblib.__version__,
    },
    'modules': {},
}

for mod_key in MODULES_TO_BUILD:
    cfg = MODULE_CONFIGS[mod_key]
    csv_path = next((p for p in cfg['csv_candidates'] if os.path.exists(p)), None)
    if csv_path is None:
        print(f"[ERRO] CSV não encontrado para {mod_key}. Verificado em: {cfg['csv_candidates']}")
        continue

    t_mod = time.time()
    jdir = os.path.join(CKPT_DIR, mod_key)
    os.makedirs(jdir, exist_ok=True)

    print(f"\n{'='*80}\nPRODUÇÃO v2.0 — {cfg['label']} ({csv_path})\n{'='*80}")
    df = pd.read_csv(csv_path)
    y_all = df['pIC50'].values.astype(np.float64)
    n_total = len(df)
    scafs_all = df['murcko_scaffold'].fillna('__ACYCLIC__').values if 'murcko_scaffold' in df.columns else None

    X_rdkit, X_ecfp, X_aval, X_maccs = load_or_extract_features(df, cfg['cache_name'])

    # ------------------------------------------------------------------
    # ETAPA 1: CALIBRAÇÃO CONFORMAL OUT-OF-FOLD SOBRE 100% DA BASE
    # ------------------------------------------------------------------
    cal_profiles = {}
    kf_splits = list(KFold(n_splits=N_OOF_FOLDS, shuffle=True, random_state=42).split(np.arange(n_total)))
    cal_profiles['oof_kfold'] = run_oof_conformal_calibration(
        mod_key, 'oof_kfold', kf_splits, df, y_all, X_rdkit, X_ecfp, X_aval, X_maccs, cfg, jdir
    )

    if CALIBRATE_SCAFFOLD_OOF and scafs_all is not None:
        gkf_splits = list(GroupKFold(n_splits=N_OOF_FOLDS).split(np.arange(n_total), y_all, scafs_all))
        cal_profiles['oof_scaffold'] = run_oof_conformal_calibration(
            mod_key, 'oof_scaffold', gkf_splits, df, y_all, X_rdkit, X_ecfp, X_aval, X_maccs, cfg, jdir
        )

    # ------------------------------------------------------------------
    # ETAPA 2: TREINO FINAL EM 100% DA BASE CURADA
    # ------------------------------------------------------------------
    t_fit = time.time()
    all_idx = np.arange(n_total)
    masks_full = fit_feature_masks(X_rdkit, X_ecfp, X_aval, X_maccs, all_idx, CORR_CUT)
    X_full = assemble_matrix(X_rdkit, X_ecfp, X_aval, X_maccs, all_idx, masks_full)

    print(f"  [Treino 100%] N={n_total}, Features={X_full.shape[1]} "
          f"(RDKit={masks_full['n_rd']}, ECFP4={len(masks_full['e_bits'])}, "
          f"Avalon={len(masks_full['a_bits'])}, MACCS={len(masks_full['m_bits'])})")

    hgb_full = HistGradientBoostingRegressor(**cfg['hgb_params'])
    hgb_full.fit(X_full, y_all)

    svr_full_bundle = fit_svr_compact(
        X_full, y_all, masks_full['n_rd'], cfg['svr_C'], cfg['svr_gamma_mult'], cfg['svr_eps']
    )
    print(f"  [Treino 100% concluído em {time.time()-t_fit:.1f}s] "
          f"Vetores de suporte SVR: {svr_full_bundle['n_support_vectors']}/{n_total} "
          f"({svr_full_bundle['n_support_vectors']/n_total*100:.1f}%)")

    # ------------------------------------------------------------------
    # ETAPA 3: MONTAGEM E SERIALIZAÇÃO DO ARTEFATO .JOBLIB
    # ------------------------------------------------------------------
    exotic_list = []
    if 'exotic_elements' in df.columns:
        ex_raw = df['exotic_elements'].dropna().astype(str)
        ex_tokens = set()
        for entry in ex_raw:
            for tok in entry.replace(';', ',').split(','):
                tok = tok.strip()
                if tok:
                    ex_tokens.add(tok)
        exotic_list = sorted(ex_tokens)

    artifact = {
        'schema_version': '2.0.0',
        'module': mod_key,
        'label': cfg['label'],
        'target_name': cfg['target_name'],
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'versions': manifest['environment'],
        'training_summary': {
            'n_molecules': int(n_total),
            'n_scaffolds': int(pd.Series(scafs_all).nunique()) if scafs_all is not None else None,
            'pIC50_min': round(float(np.min(y_all)), 4),
            'pIC50_max': round(float(np.max(y_all)), 4),
            'pIC50_mean': round(float(np.mean(y_all)), 4),
            'pIC50_std': round(float(np.std(y_all, ddof=1)), 4),
            'pIC50_median': round(float(np.median(y_all)), 4),
            'exotic_elements_preserved': exotic_list,
            'corr_cutoff': CORR_CUT,
            'n_features_total': int(X_full.shape[1]),
            'n_features_by_block': {
                'RDKit_2D': int(masks_full['n_rd']),
                'ECFP4':    int(len(masks_full['e_bits'])),
                'Avalon':   int(len(masks_full['a_bits'])),
                'MACCS':    int(len(masks_full['m_bits'])),
            },
        },
        'feature_spec': {
            'excluded_rdkit_cols': sorted(list(EXCLUDED_RDKIT_COLS)),
            'rdkit_desc_names': masks_full['rd_keep_names'],
            'ecfp4_radius': 2,
            'ecfp4_nbits': 2048,
            'ecfp4_active_bits': masks_full['e_bits'],
            'avalon_nbits': 1024,
            'avalon_active_bits': masks_full['a_bits'],
            'maccs_active_bits': masks_full['m_bits'],
            'feature_names': masks_full['feat_names'],
            'block_slices': masks_full['block_slices'],
        },
        'models': {
            'hgb': hgb_full,
            'svr': svr_full_bundle,
            'consensus_weights': {'hgb': 0.5, 'svr': 0.5},
        },
        'applicability_domain': {
            'metric': 'MaxTanimoto_ECFP4_2048',
            'thresholds': {
                'out_of_ad_lt': 0.35,
                'moderate_ad_lt': 0.50,
                'reliable_ad_ge': 0.50,
            },
            'ref_ecfp4_packed': np.packbits(X_ecfp, axis=1),
            'ref_ecfp4_popcnt': X_ecfp.sum(axis=1).astype(np.uint16),
            'ref_smiles': df['smiles'].tolist(),
            'ref_pIC50': y_all.astype(np.float32),
        },
        'conformal': {
            'sigma_formula': '|HGB - SVR| + 0.5 * (1 - MaxTanimoto) + 0.15',
            'sigma_c_tanimoto': 0.5,
            'sigma_c_floor': 0.15,
            'default_profile': 'oof_kfold',
            'profiles': cal_profiles,
        },
        'stage5_validation_reference': cfg['stage5_reference'],
    }

    artifact_path = os.path.join(OUT_DIR, cfg['artifact_filename'])
    t_dump = time.time()
    joblib.dump(artifact, artifact_path, compress=JOBLIB_COMPRESS)
    print(f"  [Serialização] Salvo em {artifact_path} ({time.time()-t_dump:.1f}s)")

    # ------------------------------------------------------------------
    # ETAPA 4: AUTOTESTE DE INTEGRIDADE (INCLUINDO ELEMENTOS EXÓTICOS SE EXISTIREM)
    # ------------------------------------------------------------------
    sample_idx = list(range(min(5, n_total)))
    if 'exotic_elements' in df.columns:
        exo_idx = np.where(df['exotic_elements'].notna() & (df['exotic_elements'].astype(str).str.strip() != ''))[0]
        if len(exo_idx) > 0:
            sample_idx.append(int(exo_idx[0]))
    sample_idx = sorted(set(sample_idx))

    sz_mb, lat_ms = verify_serialized_artifact(
        artifact_path,
        df.iloc[sample_idx],
        X_rdkit[sample_idx], X_ecfp[sample_idx], X_aval[sample_idx], X_maccs[sample_idx]
    )

    manifest['modules'][mod_key] = {
        'artifact_file': cfg['artifact_filename'],
        'size_mb': round(sz_mb, 2),
        'inference_ms_per_mol': round(lat_ms, 2),
        'training_summary': artifact['training_summary'],
        'conformal_profiles': cal_profiles,
        'stage5_validation_reference': cfg['stage5_reference'],
    }

    del X_full, hgb_full, svr_full_bundle, artifact
    gc.collect()
    print(f"  >>> Módulo {mod_key} finalizado em {(time.time()-t_mod)/60:.1f} min.")

# Salva manifesto JSON resumido ao lado dos artefatos .joblib
manifest_path = os.path.join(OUT_DIR, 'tropmol_v2_manifest.json')
with open(manifest_path, 'w', encoding='utf-8') as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)

print(f"\n{'='*80}\nETAPA 6 (PARTE 1) CONCLUÍDA — ARTEFATOS EM: {OUT_DIR}\n{'='*80}")
for mk, info in manifest['modules'].items():
    kf = info['conformal_profiles']['oof_kfold']
    print(f"  - {info['artifact_file']:18s} | {info['size_mb']:6.2f} MB | N={info['training_summary']['n_molecules']:5d} | "
          f"Feats={info['training_summary']['n_features_total']:4d} | "
          f"OOF Q2={kf['oof_metrics']['Q2_OOF']:.4f}, RMSE={kf['oof_metrics']['RMSE']:.4f} | "
          f"q_adp(90%)={kf['adaptive_q']['90%']:.4f}")
print(f"  Manifesto salvo em: {manifest_path}")
