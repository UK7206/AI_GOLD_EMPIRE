# ============================================================
#   AI Gold Empire - Purged Walk-Forward 100-Model Trainer
#   Zero-Leakage 3-Stage Chronological OOF Stacking:
#     - Phase A (2025-07-22 -> 2026-05-05) split into 5 blocks [B0..B4]
#       with 240-bar (4H) purge gap between every train/val boundary.
#     - Tier 1 (88 Citizens): expanding OOF B1..B4 on domain slice X_d
#       & specialty active_mask; diverse algos (xgb / lgb / hgb).
#     - Tier 2 (8 Heads): expanding OOF B2..B4 ONLY on unseen OOF
#       citizen reports from that head's district.
#     - Tier 3 (3 Directors): expanding OOF B3..B4 ONLY on unseen OOF
#       head reports with 3 distinct targets (alpha/defense/portfolio).
#     - Tier 4 (boss_ceo): L2 meta-judge trained on unseen B3 briefs,
#       evaluated honestly on unseen B4, refit on B3+B4 briefs.
#   Phase B (2026-05-06 -> 2026-12-17) is NEVER touched during fit!
# ============================================================

import argparse
import io
import logging
import os
import pickle
import time
import warnings
import zlib

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

import config
from data_collector import load_native_mtf_data
from empire_features import compute_empire_features
from empire_registry import (
    BOSS_SPEC,
    CITIZEN_SPECS,
    DISTRICT_CITIZENS,
    DIRECTOR_SPECS,
    HEAD_SPECS,
    CitizenSpec,
)
from empire_targets import compute_empire_targets

warnings.filterwarnings("ignore", category=UserWarning)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
#  Compact Serialization Helpers (Small VPS Footprint + Fast)
# ─────────────────────────────────────────────────────────────
def _fit_algo(algo: str, X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 42, tier: int = 1):
    """Fits one model using balanced class weighting when imbalanced."""
    pos = int((y_tr == 1).sum())
    neg = int((y_tr == 0).sum())
    if pos < 15 or neg < 15:
        return None

    spw = float(np.clip(neg / max(1, pos), 0.25, 4.0))

    if algo == "xgb":
        n_est = 65 if tier == 1 else 50
        depth = 3 if tier == 1 else 2
        mcw = max(20, min(120, len(y_tr) // 400))
        dmat = xgb.DMatrix(X_tr, label=y_tr)
        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "max_depth": depth,
            "eta": 0.04,
            "subsample": 0.75,
            "colsample_bytree": 0.8,
            "min_child_weight": mcw,
            "alpha": 2.0,
            "lambda": 10.0,
            "scale_pos_weight": spw if abs(pos / len(y_tr) - 0.5) > 0.12 else 1.0,
            "seed": seed,
            "nthread": 1,
            "verbosity": 0,
        }
        bst = xgb.train(params, dmat, num_boost_round=n_est)
        return ("xgb", bst)

    if algo == "lgb":
        n_est = 65 if tier == 1 else 45
        num_leaves = 7 if tier == 1 else 5
        min_leaf = max(25, min(250, len(y_tr) // 350))
        dset = lgb.Dataset(X_tr, label=y_tr, free_raw_data=True)
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.04,
            "num_leaves": num_leaves,
            "max_depth": 3 if tier == 1 else 2,
            "min_data_in_leaf": min_leaf,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.75,
            "bagging_freq": 1,
            "lambda_l1": 2.0,
            "lambda_l2": 10.0,
            "scale_pos_weight": spw if (tier == 1 and abs(pos / len(y_tr) - 0.5) > 0.12) else 1.0,
            "seed": seed,
            "num_threads": 1,
            "verbose": -1,
        }
        bst = lgb.train(params, dset, num_boost_round=n_est)
        return ("lgb", bst)

    if algo == "hgb":
        # Subsample cleanly if huge so fitting stays crisp and fast
        max_rows = 120000
        if len(X_tr) > max_rows:
            step = max(1, len(X_tr) // max_rows)
            X_fit, y_fit = X_tr[::step], y_tr[::step]
        else:
            X_fit, y_fit = X_tr, y_tr
        min_leaf = max(25, min(250, len(y_fit) // 300))
        clf = HistGradientBoostingClassifier(
            max_iter=55,
            max_depth=3,
            max_leaf_nodes=7,
            learning_rate=0.05,
            min_samples_leaf=min_leaf,
            l2_regularization=10.0,
            class_weight="balanced" if abs(pos / len(y_fit) - 0.5) > 0.12 else None,
            random_state=seed,
        )
        clf.fit(X_fit, y_fit)
        return ("hgb", clf)

    if algo == "logit":
        use_balanced = (tier >= 2 and abs(pos / len(y_tr) - 0.5) > 0.04) or (tier == 4)
        if tier == 4:
            # Mirror-symmetric Executive Briefs: center strictly at 0 (no bull-market mean drift!)
            mean_v = np.zeros(X_tr.shape[1], dtype=np.float32)
            scale_v = np.where(X_tr.std(axis=0) > 1e-6, X_tr.std(axis=0), 1.0).astype(np.float32)
            Xs = np.clip(X_tr / scale_v, -6.0, 6.0)
            clf = LogisticRegression(C=0.05, max_iter=300, class_weight="balanced", solver="lbfgs")
            clf.fit(Xs, y_tr)
            payload = {"mean": mean_v, "scale": scale_v, "coef": clf.coef_[0].astype(np.float32), "intercept": float(clf.intercept_[0])}
            return ("logit", payload)
        scaler = StandardScaler()
        Xs = np.clip(scaler.fit_transform(X_tr), -6.0, 6.0)
        clf = LogisticRegression(
            C=0.12,
            max_iter=300,
            class_weight="balanced" if use_balanced else None,
            solver="lbfgs",
        )
        clf.fit(Xs, y_tr)
        payload = {
            "mean": scaler.mean_.astype(np.float32),
            "scale": np.where(scaler.scale_ > 1e-8, scaler.scale_, 1.0).astype(np.float32),
            "coef": clf.coef_[0].astype(np.float32),
            "intercept": float(clf.intercept_[0]),
        }
        return ("logit", payload)

    raise ValueError(f"Unknown algo: {algo}")


def _predict_model_obj(model_tuple, X: np.ndarray) -> np.ndarray:
    if model_tuple is None:
        return np.full(len(X), 0.5, dtype=np.float32)
    kind, obj = model_tuple
    if kind == "xgb":
        return np.asarray(obj.inplace_predict(X), dtype=np.float32)
    if kind == "lgb":
        return np.asarray(obj.predict(X, num_threads=1), dtype=np.float32)
    if kind == "hgb":
        return np.asarray(obj.predict_proba(X)[:, 1], dtype=np.float32)
    if kind == "logit":
        z = ((X - obj["mean"]) / obj["scale"]).clip(-6.0, 6.0) @ obj["coef"] + obj["intercept"]
        return (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)
    raise ValueError(f"Unknown kind: {kind}")


def _serialize_model_obj(model_tuple) -> dict:
    if model_tuple is None:
        return {"kind": "neutral"}
    kind, obj = model_tuple
    if kind == "xgb":
        return {"kind": "xgb", "raw": zlib.compress(bytes(obj.save_raw(raw_format="ubj")), level=6)}
    if kind == "lgb":
        return {"kind": "lgb", "raw": zlib.compress(obj.model_to_string().encode("utf-8"), level=6)}
    if kind == "hgb":
        # Compact joblib/pickle compressed payload
        buf = io.BytesIO()
        pickle.dump(obj, buf, protocol=pickle.HIGHEST_PROTOCOL)
        return {"kind": "hgb", "raw": zlib.compress(buf.getvalue(), level=6)}
    if kind == "logit":
        return {"kind": "logit", "params": obj}
    raise ValueError(f"Unknown kind: {kind}")


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    pos_rate = float(y_true.mean()) if len(y_true) else 0.0
    p_std = float(y_prob.std()) if len(y_prob) else 0.0
    if len(y_true) < 50 or len(np.unique(y_true)) < 2:
        return {"auc": 0.5, "brier": 0.25, "brier_skill": 0.0, "logloss": 0.693, "pos_rate": pos_rate, "pred_std": p_std}
    auc = float(roc_auc_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    brier_ref = float(pos_rate * (1.0 - pos_rate))
    brier_skill = float(1.0 - brier / brier_ref) if brier_ref > 1e-6 else 0.0
    ll = float(log_loss(y_true, y_prob))
    return {"auc": auc, "brier": brier, "brier_skill": brier_skill, "logloss": ll, "pos_rate": pos_rate, "pred_std": p_std}


def _train_single_citizen(
    spec: CitizenSpec,
    X_sub: np.ndarray,
    y_all: np.ndarray,
    act_mask: np.ndarray | None,
    valid_target: np.ndarray,
    blocks: list[tuple[int, int]],
    purge_gap: int,
    seed: int,
):
    """Runs expanding purged walk-forward OOF (B1..B4) + final full Phase-A fit for one Citizen."""
    n = len(y_all)
    oof_pred = np.full(n, 0.5, dtype=np.float32)
    oof_active = act_mask.astype(np.float32) if act_mask is not None else np.ones(n, dtype=np.float32)
    eval_mask = np.zeros(n, dtype=bool)
    used_fallback_uncond = False

    # Train/OOF across expanding blocks: [0..k-1] -> val [k] for k=1..4
    for k in range(1, len(blocks)):
        tr_end = max(0, blocks[k][0] - purge_gap)
        va_start, va_end = blocks[k]
        tr_idx = np.arange(0, tr_end)
        va_idx = np.arange(va_start, va_end)

        tr_ok = valid_target[tr_idx] == 1
        va_ok = valid_target[va_idx] == 1
        if act_mask is not None:
            tr_act_ok = tr_ok & (act_mask[tr_idx] > 0.5)
            va_act_ok = va_ok & (act_mask[va_idx] > 0.5)
            # Only use conditional subset if enough active training samples exist
            if tr_act_ok.sum() >= 300:
                tr_sel = tr_idx[tr_act_ok]
            else:
                tr_sel = tr_idx[tr_ok]
                used_fallback_uncond = True
            va_sel = va_idx[va_act_ok]
        else:
            tr_sel = tr_idx[tr_ok]
            va_sel = va_idx[va_ok]

        if len(tr_sel) < 200 or len(va_sel) == 0:
            continue

        mdl = _fit_algo(spec.algo, X_sub[tr_sel], y_all[tr_sel], seed=seed + k, tier=1)
        if mdl is None:
            continue
        oof_pred[va_sel] = _predict_model_obj(mdl, X_sub[va_sel])
        eval_mask[va_sel] = True

    # Honest OOS metrics strictly on unseen active OOF bars!
    m = _compute_metrics(y_all[eval_mask], oof_pred[eval_mask]) if eval_mask.sum() >= 50 else _compute_metrics(np.array([]), np.array([]))
    active_rate = float(act_mask.mean()) if act_mask is not None else 1.0

    # Neutralize broken/collapsed citizens automatically so they never inject noise
    neutralized = (m["auc"] < 0.502) or (m["pred_std"] < 0.003) or (eval_mask.sum() < 100)

    # Final Phase-A fit (strictly <= TRAIN_END_DATE)
    full_ok = valid_target == 1
    if act_mask is not None and (full_ok & (act_mask > 0.5)).sum() >= 300 and not used_fallback_uncond:
        final_sel = np.where(full_ok & (act_mask > 0.5))[0]
    else:
        final_sel = np.where(full_ok)[0]
    final_mdl = None if neutralized else _fit_algo(spec.algo, X_sub[final_sel], y_all[final_sel], seed=seed + 99, tier=1)

    if neutralized:
        oof_pred[:] = 0.5

    row = {
        "model": spec.name,
        "tier": 1,
        "district": spec.district,
        "algo": spec.algo,
        "target": spec.target,
        "n_features": X_sub.shape[1],
        "active_col": spec.active_col or "ALL",
        "active_rate": round(active_rate, 4),
        "oos_samples": int(eval_mask.sum()),
        "oos_auc": round(m["auc"], 4),
        "oos_brier_skill": round(m["brier_skill"], 4),
        "oos_logloss": round(m["logloss"], 4),
        "pred_std": round(m["pred_std"], 4),
        "neutralized": bool(neutralized),
    }
    return spec.name, oof_pred, oof_active, _serialize_model_obj(final_mdl), row


def build_boss_brief_for_side(
    head_preds: dict[str, np.ndarray],
    dir_preds: dict[str, np.ndarray],
    side: float,
) -> tuple[np.ndarray, list[str]]:
    """
    Constructs symmetric Tier-4 Executive Brief matrix for candidate direction
    `side` (+1.0 = BUY brief, -1.0 = SELL brief) ONLY from Tier-2 & Tier-3 reports.
    All directional signals are centered strictly at 0.50 (zero bull-regime bias!).
    """
    s = float(side)
    alpha_s = (s * (dir_preds["dir_alpha"] - 0.5)).astype(np.float32)
    def_c = (dir_preds["dir_defense"] - 0.5).astype(np.float32)
    port_c = (dir_preds["dir_portfolio"] - 0.5).astype(np.float32)
    reg_c = (head_preds["head_regime"] - 0.5).astype(np.float32)
    risk_c = (head_preds["head_risk_exit"] - 0.5).astype(np.float32)

    cols = [alpha_s, def_c, port_c, reg_c, risk_c]
    names = ["signed_dir_alpha", "dir_defense_c", "dir_portfolio_c", "head_regime_c", "head_risk_exit_c"]
    agree_sum = np.zeros_like(alpha_s, dtype=np.float32)
    for h_nm in ("head_price_action", "head_smc", "head_mtf", "head_levels", "head_momentum", "head_session"):
        signed = (s * (head_preds[h_nm] - 0.5)).astype(np.float32)
        cols.append(signed)
        names.append(f"signed_{h_nm}")
        agree_sum += (signed > 0.0).astype(np.float32)
    cols.append(((agree_sum / 6.0) - 0.5).astype(np.float32))
    names.append("head_agree_c")
    return np.column_stack(cols).astype(np.float32), names


def build_boss_brief_matrix(head_preds: dict[str, np.ndarray], dir_preds: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    Xb, names = build_boss_brief_for_side(head_preds, dir_preds, +1.0)
    return Xb, np.ones(len(Xb), dtype=np.float32), names


def train_empire(use_full_production: bool = False, n_jobs: int = -1) -> dict:
    t0 = time.time()
    train_end = config.OOS_END_DATE if use_full_production else config.TRAIN_END_DATE
    phase_label = "PHASE C (FULL PROD)" if use_full_production else f"PHASE A (STRICT <= {train_end}, B1..B4 OOF)"
    logger.info("=" * 68)
    logger.info(f"AI GOLD EMPIRE 100-MODEL TRAINING | {phase_label}")
    logger.info("=" * 68)

    # 1. Load compact native multi-TF data (strictly cut at train_end!)
    frames = load_native_mtf_data(start_date=config.WARMUP_START_DATE, end_date=train_end)
    df_feat = compute_empire_features(frames, trim_start=config.TRAIN_START_DATE, trim_end=train_end)
    df_tgt = compute_empire_targets(df_feat)

    valid_target = df_tgt["valid_target"].to_numpy(dtype=np.int8)
    n = len(df_feat)
    logger.info(f"Feature Matrix: {df_feat.shape} | Targets: {df_tgt.shape} | Date range: {df_feat.index.min()} -> {df_feat.index.max()}")

    # 5 Chronological Walk-Forward Blocks [B0, B1, B2, B3, B4]
    edges = np.linspace(0, n, 6, dtype=int)
    blocks = [(int(edges[i]), int(edges[i + 1])) for i in range(5)]
    purge_gap = int(getattr(config, "PURGE_GAP_BARS", 240))
    logger.info(f"Walk-forward blocks (purge={purge_gap} bars): {blocks}")

    scorecard = []
    bundle_citizens = {}

    # ── TIER 1: 88 Micro-Specialist Citizens (Parallel across CPU cores) ──
    logger.info("--- Training Tier-1 Citizens (88 unique specialists) ---")
    t1 = time.time()
    tasks = []
    for idx, spec in enumerate(CITIZEN_SPECS):
        X_sub = df_feat[list(spec.features)].to_numpy(dtype=np.float32)
        y_arr = df_tgt[spec.target].to_numpy(dtype=np.int8)
        act_arr = df_feat[spec.active_col].to_numpy(dtype=np.float32) if spec.active_col else None
        tasks.append((spec, X_sub, y_arr, act_arr, valid_target, blocks, purge_gap, 100 + idx * 17))

    workers = os.cpu_count() if n_jobs == -1 else max(1, n_jobs)
    workers = max(1, min(workers - 2, 12))
    results = Parallel(n_jobs=workers, prefer="threads")(
        delayed(_train_single_citizen)(*args) for args in tasks
    )

    oof_cit_prob: dict[str, np.ndarray] = {}
    oof_cit_act: dict[str, np.ndarray] = {}
    for name, oof_p, oof_a, ser_mdl, row in results:
        oof_cit_prob[name] = oof_p
        oof_cit_act[name] = oof_a
        bundle_citizens[name] = {
            "spec_features": list(next(s.features for s in CITIZEN_SPECS if s.name == name)),
            "active_col": next(s.active_col for s in CITIZEN_SPECS if s.name == name),
            "district": row["district"],
            "algo": row["algo"],
            "neutralized": row["neutralized"],
            "model": ser_mdl,
        }
        scorecard.append(row)

    active_cits = sum(1 for r in scorecard if not r["neutralized"])
    mean_c_auc = float(np.mean([r["oos_auc"] for r in scorecard]))
    logger.info(
        f"Tier-1 complete in {time.time() - t1:.1f}s | Active: {active_cits}/88 | "
        f"Mean OOS AUC: {mean_c_auc:.4f} | Max: {max(r['oos_auc'] for r in scorecard):.4f}"
    )

    # ── TIER 2: 8 District Heads (Strictly on unseen B1..B4 OOF Citizens) ──
    logger.info("--- Training Tier-2 District Heads (8 models on unseen OOF B1..B4) ---")
    bundle_heads = {}
    oof_head_prob: dict[str, np.ndarray] = {}

    for h_idx, (h_name, h_spec) in enumerate(HEAD_SPECS.items()):
        c_names = DISTRICT_CITIZENS[h_spec["district"]]
        cols_p = [oof_cit_prob[c] for c in c_names]
        cols_a = [oof_cit_act[c] for c in c_names]
        X_head = np.column_stack(cols_p + cols_a).astype(np.float32)
        y_head = df_tgt[h_spec["target"]].to_numpy(dtype=np.int8)

        oof_h = np.full(n, 0.5, dtype=np.float32)
        eval_mask = np.zeros(n, dtype=bool)

        # Expanding walk-forward on unseen B1..B4 -> OOF on B2..B4
        for k in range(2, len(blocks)):
            tr_start = blocks[1][0]
            tr_end = max(tr_start, blocks[k][0] - purge_gap)
            va_start, va_end = blocks[k]
            tr_idx = np.arange(tr_start, tr_end)
            va_idx = np.arange(va_start, va_end)
            tr_sel = tr_idx[valid_target[tr_idx] == 1]
            va_sel = va_idx[valid_target[va_idx] == 1]
            mdl = _fit_algo(h_spec["algo"], X_head[tr_sel], y_head[tr_sel], seed=500 + h_idx * 11 + k, tier=2)
            if mdl is not None:
                oof_h[va_sel] = _predict_model_obj(mdl, X_head[va_sel])
                eval_mask[va_sel] = True

        m = _compute_metrics(y_head[eval_mask], oof_h[eval_mask])
        oof_head_prob[h_name] = oof_h

        # Refit final Head strictly on unseen OOF B1..B4
        fit_idx = np.arange(blocks[1][0], n)
        fit_sel = fit_idx[valid_target[fit_idx] == 1]
        final_h = _fit_algo(h_spec["algo"], X_head[fit_sel], y_head[fit_sel], seed=600 + h_idx, tier=2)
        bundle_heads[h_name] = {
            "district": h_spec["district"],
            "citizens": list(c_names),
            "algo": h_spec["algo"],
            "model": _serialize_model_obj(final_h),
        }
        scorecard.append({
            "model": h_name,
            "tier": 2,
            "district": h_spec["district"],
            "algo": h_spec["algo"],
            "target": h_spec["target"],
            "n_features": X_head.shape[1],
            "active_col": "OOF_B1_B4",
            "active_rate": 1.0,
            "oos_samples": int(eval_mask.sum()),
            "oos_auc": round(m["auc"], 4),
            "oos_brier_skill": round(m["brier_skill"], 4),
            "oos_logloss": round(m["logloss"], 4),
            "pred_std": round(m["pred_std"], 4),
            "neutralized": False,
        })
        logger.info(f"  {h_name:<18} ({h_spec['algo']:<5}) | OOS AUC={m['auc']:.4f} | std={m['pred_std']:.4f} | BrierSkill={m['brier_skill']:+.4f}")

    # ── TIER 3: 3 Senior Directors (Strictly on unseen B2..B4 OOF Heads) ──
    logger.info("--- Training Tier-3 Senior Directors (3 models on unseen OOF B2..B4) ---")
    bundle_directors = {}
    oof_dir_prob: dict[str, np.ndarray] = {}

    for d_idx, (d_name, d_spec) in enumerate(DIRECTOR_SPECS.items()):
        h_names = list(d_spec["heads"])
        X_dir = np.column_stack([oof_head_prob[h] for h in h_names]).astype(np.float32)
        y_dir = df_tgt[d_spec["target"]].to_numpy(dtype=np.int8)

        oof_d = np.full(n, 0.5, dtype=np.float32)
        eval_mask = np.zeros(n, dtype=bool)
        for k in range(3, len(blocks)):
            tr_start = blocks[2][0]
            tr_end = max(tr_start, blocks[k][0] - purge_gap)
            va_start, va_end = blocks[k]
            tr_idx = np.arange(tr_start, tr_end)
            va_idx = np.arange(va_start, va_end)
            tr_sel = tr_idx[valid_target[tr_idx] == 1]
            va_sel = va_idx[valid_target[va_idx] == 1]
            mdl = _fit_algo(d_spec["algo"], X_dir[tr_sel], y_dir[tr_sel], seed=800 + d_idx * 13 + k, tier=3)
            if mdl is not None:
                oof_d[va_sel] = _predict_model_obj(mdl, X_dir[va_sel])
                eval_mask[va_sel] = True

        m = _compute_metrics(y_dir[eval_mask], oof_d[eval_mask])
        oof_dir_prob[d_name] = oof_d

        fit_idx = np.arange(blocks[2][0], n)
        fit_sel = fit_idx[valid_target[fit_idx] == 1]
        final_d = _fit_algo(d_spec["algo"], X_dir[fit_sel], y_dir[fit_sel], seed=900 + d_idx, tier=3)
        bundle_directors[d_name] = {
            "heads": h_names,
            "algo": d_spec["algo"],
            "model": _serialize_model_obj(final_d),
        }
        scorecard.append({
            "model": d_name,
            "tier": 3,
            "district": "executive",
            "algo": d_spec["algo"],
            "target": d_spec["target"],
            "n_features": X_dir.shape[1],
            "active_col": "OOF_B2_B4",
            "active_rate": 1.0,
            "oos_samples": int(eval_mask.sum()),
            "oos_auc": round(m["auc"], 4),
            "oos_brier_skill": round(m["brier_skill"], 4),
            "oos_logloss": round(m["logloss"], 4),
            "pred_std": round(m["pred_std"], 4),
            "neutralized": False,
        })
        logger.info(f"  {d_name:<18} ({d_spec['algo']:<5}) | OOS AUC={m['auc']:.4f} | std={m['pred_std']:.4f} | BrierSkill={m['brier_skill']:+.4f}")

    # ── TIER 4: 1 Supreme CEO Boss Meta-Judge (Symmetric BUY + SELL Briefs on unseen B3->B4) ──
    logger.info("--- Training Tier-4 Supreme Boss CEO (boss_ceo symmetric on unseen OOF B3->B4) ---")
    Xb_buy, boss_feat_names = build_boss_brief_for_side(oof_head_prob, oof_dir_prob, +1.0)
    Xb_sell, _ = build_boss_brief_for_side(oof_head_prob, oof_dir_prob, -1.0)
    y_buy_win = df_tgt["y_trade_buy_win"].to_numpy(dtype=np.int8)
    y_sell_win = df_tgt["y_trade_sell_win"].to_numpy(dtype=np.int8)

    tr_b_idx = np.arange(blocks[3][0], max(blocks[3][0], blocks[4][0] - purge_gap))
    va_b_idx = np.arange(blocks[4][0], blocks[4][1])
    tr_b_sel = tr_b_idx[valid_target[tr_b_idx] == 1]
    va_b_sel = va_b_idx[valid_target[va_b_idx] == 1]

    # Stack BOTH BUY and SELL briefs cleanly -> 100% direction-symmetric, zero bull-rally bias!
    X_boss_tr = np.vstack([Xb_buy[tr_b_sel], Xb_sell[tr_b_sel]])
    y_boss_tr = np.concatenate([y_buy_win[tr_b_sel], y_sell_win[tr_b_sel]])
    X_boss_va = np.vstack([Xb_buy[va_b_sel], Xb_sell[va_b_sel]])
    y_boss_va = np.concatenate([y_buy_win[va_b_sel], y_sell_win[va_b_sel]])

    val_boss = _fit_algo(BOSS_SPEC["algo"], X_boss_tr, y_boss_tr, seed=1001, tier=4)
    p_boss_va = _predict_model_obj(val_boss, X_boss_va)
    m_boss = _compute_metrics(y_boss_va, p_boss_va)
    pb_b4 = _predict_model_obj(val_boss, Xb_buy[va_b_sel])
    ps_b4 = _predict_model_obj(val_boss, Xb_sell[va_b_sel])
    auc_b4_buy = float(roc_auc_score(y_buy_win[va_b_sel], pb_b4))
    auc_b4_sell = float(roc_auc_score(y_sell_win[va_b_sel], ps_b4))
    logger.info(f"  B4 Symmetric AUC: BUY={auc_b4_buy:.4f} | SELL={auc_b4_sell:.4f} | Combined={m_boss['auc']:.4f}")

    fit_b_idx = np.arange(blocks[3][0], n)
    fit_b_sel = fit_b_idx[valid_target[fit_b_idx] == 1]
    X_boss_fit = np.vstack([Xb_buy[fit_b_sel], Xb_sell[fit_b_sel]])
    y_boss_fit = np.concatenate([y_buy_win[fit_b_sel], y_sell_win[fit_b_sel]])
    final_boss = _fit_algo(BOSS_SPEC["algo"], X_boss_fit, y_boss_fit, seed=1002, tier=4)

    scorecard.append({
        "model": "boss_ceo",
        "tier": 4,
        "district": "supreme",
        "algo": BOSS_SPEC["algo"],
        "target": "y_boss_sym_net_win_90m",
        "n_features": X_boss_fit.shape[1],
        "active_col": "OOF_B3_B4_SYM",
        "active_rate": 1.0,
        "oos_samples": int(len(y_boss_va)),
        "oos_auc": round(m_boss["auc"], 4),
        "oos_brier_skill": round(m_boss["brier_skill"], 4),
        "oos_logloss": round(m_boss["logloss"], 4),
        "pred_std": round(m_boss["pred_std"], 4),
        "neutralized": False,
    })
    logger.info(
        f"  boss_ceo           ({BOSS_SPEC['algo']:<5}) | OOS AUC={m_boss['auc']:.4f} | "
        f"std={m_boss['pred_std']:.4f} | BrierSkill={m_boss['brier_skill']:+.4f} | "
        f"B4 win_base={y_boss_va.mean():.3f}"
    )

    # Save bundle (compact compressed pickle) & scorecard CSV
    assert len(scorecard) == 100, f"Scorecard expected 100 models, got {len(scorecard)}"
    raw_cols = {"open_raw", "high_raw", "low_raw", "close_raw", "atr_14_raw", "spread_price"}
    bundle = {
        "version": "empire_v2_purged_wf",
        "trained_through": train_end,
        "total_models": 100,
        "active_citizens": active_cits,
        "all_feature_cols": [c for c in df_feat.columns if c not in raw_cols],
        "citizens": bundle_citizens,
        "heads": bundle_heads,
        "directors": bundle_directors,
        "boss": {
            "algo": BOSS_SPEC["algo"],
            "feature_names": boss_feat_names,
            "model": _serialize_model_obj(final_boss),
        },
        "boss_b4_metrics": m_boss,
    }

    tmp_bundle = config.EMPIRE_BUNDLE_PATH + ".tmp"
    with open(tmp_bundle, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_bundle, config.EMPIRE_BUNDLE_PATH)
    bundle_mb = os.path.getsize(config.EMPIRE_BUNDLE_PATH) / (1024 * 1024)

    sc_df = pd.DataFrame(scorecard)
    sc_df.to_csv(config.EMPIRE_SCORECARD_PATH, index=False)

    # Quick diagnostic on B4 boss probability quantiles
    q = np.quantile(p_boss_va, [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    logger.info(f"B4 boss_ceo quantiles [10,25,50,75,90,95,99%]: {[round(float(x), 4) for x in q]}")
    logger.info(f"Saved bundle: {config.EMPIRE_BUNDLE_PATH} ({bundle_mb:.2f} MB) | Scorecard: {config.EMPIRE_SCORECARD_PATH}")
    logger.info(f"Total training time: {time.time() - t0:.1f}s")
    return {"bundle_mb": bundle_mb, "active_citizens": active_cits, "boss_metrics": m_boss, "scorecard": sc_df}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Train AI Gold Empire 100-model hierarchy")
    parser.add_argument("--full-production", action="store_true", help="Fit Phase-C production bundle through OOS_END_DATE")
    parser.add_argument("--jobs", type=int, default=-1, help="Parallel worker count")
    args = parser.parse_args()
    train_empire(use_full_production=args.full_production, n_jobs=args.jobs)
