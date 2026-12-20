# ============================================================
#   AI Gold Empire - Ultra-Fast (<150 ms) Hierarchical Inference
#   Reconstructs raw XGBoost Boosters (inplace_predict),
#   LightGBM Boosters, HistGB, and pure-NumPy L2 linear judges.
#   Provides BOTH live single-candle `predict_empire(...)` and
#   high-speed vectorized `predict_empire_batch(...)`.
# ============================================================

import os
import pickle
import time
import zlib

import lightgbm as lgb
import numpy as np
import xgboost as xgb
import pandas as pd

import config
from empire_features import compute_empire_features
from empire_registry import CITIZEN_SPECS, DISTRICT_CITIZENS, DIRECTOR_SPECS, HEAD_SPECS

_RUNTIME_CACHE: dict | None = None


def _deserialize_model(ser: dict):
    kind = ser.get("kind", "neutral")
    if kind == "neutral":
        return ("neutral", None)
    if kind == "xgb":
        bst = xgb.Booster()
        bst.load_model(bytearray(zlib.decompress(ser["raw"])))
        bst.set_param({"nthread": 1})
        return ("xgb", bst)
    if kind == "lgb":
        bst = lgb.Booster(model_str=zlib.decompress(ser["raw"]).decode("utf-8"))
        return ("lgb", bst)
    if kind == "hgb":
        clf = pickle.loads(zlib.decompress(ser["raw"]))
        return ("hgb", clf)
    if kind == "logit":
        return ("logit", ser["params"])
    raise ValueError(f"Unsupported serialized model kind: {kind}")


def _pred_fast(mdl_tuple, X_2d: np.ndarray) -> np.ndarray:
    kind, obj = mdl_tuple
    if kind == "neutral" or obj is None:
        return np.full(X_2d.shape[0], 0.5, dtype=np.float32)
    if kind == "xgb":
        return np.asarray(obj.inplace_predict(X_2d), dtype=np.float32)
    if kind == "lgb":
        return np.asarray(obj.predict(X_2d, num_threads=1), dtype=np.float32)
    if kind == "hgb":
        return np.asarray(obj.predict_proba(X_2d)[:, 1], dtype=np.float32)
    if kind == "logit":
        z = ((X_2d - obj["mean"]) / obj["scale"]).clip(-6.0, 6.0) @ obj["coef"] + obj["intercept"]
        return (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)
    raise ValueError(f"Unknown kind: {kind}")


def _pred_fast_single(mdl_tuple, x_1d_2d: np.ndarray) -> float:
    kind, obj = mdl_tuple
    if kind == "neutral" or obj is None:
        return 0.5
    if kind == "xgb":
        return float(obj.inplace_predict(x_1d_2d)[0])
    if kind == "lgb":
        return float(obj.predict(x_1d_2d, num_threads=1)[0])
    if kind == "hgb":
        # Fast direct tree traversal / predict_proba without DataFrame overhead
        return float(obj._raw_predict(x_1d_2d)[0, 0]) if False else float(1.0 / (1.0 + np.exp(-np.clip(float(obj.decision_function(x_1d_2d)[0]), -20.0, 20.0))))
    if kind == "logit":
        z = float(np.dot(np.clip((x_1d_2d[0] - obj["mean"]) / obj["scale"], -6.0, 6.0), obj["coef"]) + obj["intercept"])
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))))
    return 0.5


def load_empire_runtime(bundle_path: str = config.EMPIRE_BUNDLE_PATH, force_reload: bool = False) -> dict:
    global _RUNTIME_CACHE
    if _RUNTIME_CACHE is not None and not force_reload:
        return _RUNTIME_CACHE
    if not os.path.exists(bundle_path):
        raise FileNotFoundError(f"Empire bundle missing: {bundle_path}. Run empire_trainer.py first.")
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)

    citizens = {}
    for c_name, entry in bundle["citizens"].items():
        citizens[c_name] = {
            "features": entry["spec_features"],
            "active_col": entry["active_col"],
            "district": entry["district"],
            "algo": entry["algo"],
            "neutralized": entry["neutralized"],
            "model": _deserialize_model(entry["model"]),
        }
    heads = {}
    for h_name, entry in bundle["heads"].items():
        heads[h_name] = {
            "district": entry["district"],
            "citizens": entry["citizens"],
            "algo": entry["algo"],
            "model": _deserialize_model(entry["model"]),
        }
    directors = {}
    for d_name, entry in bundle["directors"].items():
        directors[d_name] = {
            "heads": entry["heads"],
            "algo": entry["algo"],
            "model": _deserialize_model(entry["model"]),
        }
    boss = {
        "algo": bundle["boss"]["algo"],
        "feature_names": bundle["boss"]["feature_names"],
        "model": _deserialize_model(bundle["boss"]["model"]),
    }

    _RUNTIME_CACHE = {
        "version": bundle.get("version", "unknown"),
        "trained_through": bundle.get("trained_through", ""),
        "total_models": bundle.get("total_models", 100),
        "active_citizens": bundle.get("active_citizens", 0),
        "all_feature_cols": bundle["all_feature_cols"],
        "citizens": citizens,
        "heads": heads,
        "directors": directors,
        "boss": boss,
    }
    return _RUNTIME_CACHE


def _prepare_col_indices(rt: dict, df_cols: list[str]) -> dict:
    """Caches integer column indices once per schema so live inference uses zero DataFrame slicing."""
    key = tuple(df_cols)
    if rt.get("_col_key") == key:
        return rt["_col_idx"]
    col_pos = {c: i for i, c in enumerate(df_cols)}
    c_idx = {}
    for c_name, c_entry in rt["citizens"].items():
        c_idx[c_name] = (
            np.array([col_pos[col] for col in c_entry["features"]], dtype=np.int32),
            col_pos[c_entry["active_col"]] if c_entry["active_col"] else -1,
        )
    rt["_col_key"] = key
    rt["_col_idx"] = c_idx
    return c_idx


def predict_from_feature_row(row_arr: np.ndarray, df_cols: list[str], rt: dict | None = None) -> dict:
    """
    Executes the FULL 100-model hierarchy on a single 1D float32 feature vector.
    Measured latency: ~5-40 ms total on CPU!
    """
    t0 = time.perf_counter()
    if rt is None:
        rt = load_empire_runtime()
    c_idx_map = _prepare_col_indices(rt, df_cols)

    # 1. Tier-1: 88 Micro-Specialist Citizens
    cit_prob: dict[str, float] = {}
    cit_act: dict[str, float] = {}
    active_count = 0

    for spec in CITIZEN_SPECS:
        name = spec.name
        c_entry = rt["citizens"][name]
        feat_pos, act_pos = c_idx_map[name]
        is_active = 1.0 if (act_pos < 0 or row_arr[act_pos] > 0.5) else 0.0
        cit_act[name] = is_active
        if is_active > 0.5:
            active_count += 1
        if c_entry["neutralized"] or is_active < 0.5:
            cit_prob[name] = 0.5
        else:
            x_slice = row_arr[feat_pos].reshape(1, -1)
            cit_prob[name] = _pred_fast_single(c_entry["model"], x_slice)

    # 2. Tier-2: 8 District Heads
    head_probs: dict[str, float] = {}
    for h_name, h_entry in rt["heads"].items():
        c_names = h_entry["citizens"]
        vals = [cit_prob[c] for c in c_names] + [cit_act[c] for c in c_names]
        xh = np.asarray(vals, dtype=np.float32).reshape(1, -1)
        head_probs[h_name] = _pred_fast_single(h_entry["model"], xh)

    # 3. Tier-3: 3 Senior Directors
    dir_probs: dict[str, float] = {}
    for d_name, d_entry in rt["directors"].items():
        xd = np.asarray([head_probs[h] for h in d_entry["heads"]], dtype=np.float32).reshape(1, -1)
        dir_probs[d_name] = _pred_fast_single(d_entry["model"], xd)

    # 4. Tier-4: 1 Supreme CEO Boss Meta-Judge (Mirror-symmetric BUY & SELL evaluation!)
    alpha = dir_probs["dir_alpha"]
    def_c = dir_probs["dir_defense"] - 0.5
    port_c = dir_probs["dir_portfolio"] - 0.5
    reg_c = head_probs["head_regime"] - 0.5
    risk_c = head_probs["head_risk_exit"] - 0.5
    d_heads = ("head_price_action", "head_smc", "head_mtf", "head_levels", "head_momentum", "head_session")

    def _brief(side_val: float) -> np.ndarray:
        signed_h = [side_val * (head_probs[h] - 0.5) for h in d_heads]
        agree_c = (sum(1.0 for v in signed_h if v > 0.0) / 6.0) - 0.5
        return np.asarray(
            [side_val * (alpha - 0.5), def_c, port_c, reg_c, risk_c] + signed_h + [agree_c],
            dtype=np.float32,
        ).reshape(1, -1)

    p_buy = _pred_fast_single(rt["boss"]["model"], _brief(+1.0))
    p_sell = _pred_fast_single(rt["boss"]["model"], _brief(-1.0))
    if p_buy >= p_sell:
        cand_dir = "BUY"
        boss_prob = p_buy
    else:
        cand_dir = "SELL"
        boss_prob = p_sell
    alpha_edge = abs(alpha - 0.5)
    defense = dir_probs["dir_defense"]
    portfolio = dir_probs["dir_portfolio"]
    side_sign = 1.0 if cand_dir == "BUY" else -1.0
    agree_ratio = sum(1.0 for h in d_heads if side_sign * (head_probs[h] - 0.5) > 0.0) / 6.0
    regime_adx = float(row_arr[df_cols.index("reg_adx_14")]) if "reg_adx_14" in df_cols else 999.0
    regime_ker = abs(float(row_arr[df_cols.index("reg_ker_20")])) if "reg_ker_20" in df_cols else 999.0
    regime_chop = regime_adx < float(getattr(config, "CHOP_ADX_MAX", 14.0)) and regime_ker < float(getattr(config, "CHOP_KER_MAX", 0.18))

    # Decision policy (Boss symmetric balanced prob >= BOSS_CONF_MIN + Defense survival veto)
    boss_min = float(getattr(config, "BOSS_CONF_MIN", 0.52))
    edge_min = float(getattr(config, "ALPHA_EDGE_MIN", 0.0))
    def_min = float(getattr(config, "DEFENSE_SURVIVAL_MIN", 0.45))
    min_agree = float(getattr(config, "MIN_HEAD_AGREEMENT", 0.667))

    if boss_prob >= boss_min and alpha_edge >= edge_min and defense >= def_min and agree_ratio >= min_agree and not regime_chop:
        decision = cand_dir
    else:
        decision = "HOLD"

    # Top active citizen contributors for transparent trade journaling
    active_devs = sorted(
        [(k, round(v, 3)) for k, v in cit_prob.items() if cit_act[k] > 0.5 and abs(v - 0.5) > 0.01],
        key=lambda kv: abs(kv[1] - 0.5),
        reverse=True,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "decision": decision,
        "candidate_dir": cand_dir,
        "confidence": round(boss_prob, 4),
        "p_buy": round(p_buy, 4),
        "p_sell": round(p_sell, 4),
        "alpha_dir": round(alpha, 4),
        "alpha_edge": round(alpha_edge, 4),
        "defense_survival": round(defense, 4),
        "portfolio_runner": round(portfolio, 4),
        "head_agree_ratio": round(agree_ratio, 3),
        "regime_chop": regime_chop,
        "regime_adx": round(regime_adx, 3),
        "regime_ker": round(regime_ker, 3),
        "active_citizens": active_count,
        "directors": {k: round(v, 4) for k, v in dir_probs.items()},
        "heads": {k: round(v, 4) for k, v in head_probs.items()},
        "top_citizens": active_devs[:8],
        "latency_ms": round(latency_ms, 2),
    }


def predict_empire(df_feat: pd.DataFrame, rt: dict | None = None) -> dict:
    """Predicts on the latest row of a precomputed feature DataFrame."""
    if rt is None:
        rt = load_empire_runtime()
    feat_cols = rt["all_feature_cols"]
    last_row = df_feat[feat_cols].iloc[-1].to_numpy(dtype=np.float32)
    return predict_from_feature_row(last_row, feat_cols, rt=rt)


def predict_empire_live(frames: dict[str, pd.DataFrame], rt: dict | None = None) -> tuple[dict, pd.DataFrame]:
    """Computes live features from multi-TF frames & returns (boss_result, df_feat)."""
    if rt is None:
        rt = load_empire_runtime()
    df_feat = compute_empire_features(frames)
    res = predict_empire(df_feat, rt=rt)
    return res, df_feat


def predict_empire_batch(df_feat: pd.DataFrame, rt: dict | None = None) -> pd.DataFrame:
    """
    Ultra-fast vectorized inference across hundreds of thousands of bars.
    Exact parity with live `predict_from_feature_row`.
    """
    if rt is None:
        rt = load_empire_runtime()
    feat_cols = rt["all_feature_cols"]
    n = len(df_feat)

    # 1. Tier-1 Citizens
    cit_prob: dict[str, np.ndarray] = {}
    cit_act: dict[str, np.ndarray] = {}
    for spec in CITIZEN_SPECS:
        name = spec.name
        c_entry = rt["citizens"][name]
        act_arr = df_feat[c_entry["active_col"]].to_numpy(dtype=np.float32) if c_entry["active_col"] else np.ones(n, dtype=np.float32)
        cit_act[name] = act_arr
        probs = np.full(n, 0.5, dtype=np.float32)
        if not c_entry["neutralized"]:
            mask = act_arr > 0.5
            if np.any(mask):
                X_sub = df_feat[c_entry["features"]].to_numpy(dtype=np.float32)
                if np.all(mask):
                    probs = _pred_fast(c_entry["model"], X_sub)
                else:
                    probs[mask] = _pred_fast(c_entry["model"], X_sub[mask])
        cit_prob[name] = probs

    # 2. Tier-2 District Heads
    head_probs: dict[str, np.ndarray] = {}
    for h_name, h_entry in rt["heads"].items():
        c_names = h_entry["citizens"]
        X_h = np.column_stack([cit_prob[c] for c in c_names] + [cit_act[c] for c in c_names]).astype(np.float32)
        head_probs[h_name] = _pred_fast(h_entry["model"], X_h)

    # 3. Tier-3 Senior Directors
    dir_probs: dict[str, np.ndarray] = {}
    for d_name, d_spec in rt["directors"].items():
        X_d = np.column_stack([head_probs[h] for h in d_spec["heads"]]).astype(np.float32)
        dir_probs[d_name] = _pred_fast(d_spec["model"], X_d)

    # 4. Tier-4 Supreme Boss (Mirror-symmetric BUY & SELL evaluation!)
    alpha = dir_probs["dir_alpha"]
    def_c = (dir_probs["dir_defense"] - 0.5).astype(np.float32)
    port_c = (dir_probs["dir_portfolio"] - 0.5).astype(np.float32)
    reg_c = (head_probs["head_regime"] - 0.5).astype(np.float32)
    risk_c = (head_probs["head_risk_exit"] - 0.5).astype(np.float32)
    d_heads = ("head_price_action", "head_smc", "head_mtf", "head_levels", "head_momentum", "head_session")

    def _mat(side_val: float) -> np.ndarray:
        sc = [(side_val * (head_probs[h] - 0.5)).astype(np.float32) for h in d_heads]
        ag = (sum((c > 0.0).astype(np.float32) for c in sc) / 6.0) - 0.5
        return np.column_stack(
            [(side_val * (alpha - 0.5)).astype(np.float32), def_c, port_c, reg_c, risk_c] + sc + [ag.astype(np.float32)]
        ).astype(np.float32)

    p_buy = _pred_fast(rt["boss"]["model"], _mat(+1.0))
    p_sell = _pred_fast(rt["boss"]["model"], _mat(-1.0))
    side = np.where(p_buy >= p_sell, 1.0, -1.0).astype(np.float32)
    boss_prob = np.maximum(p_buy, p_sell).astype(np.float32)
    alpha_edge = np.abs(alpha - 0.5).astype(np.float32)
    agree_ratio = (
        sum(((side * (head_probs[h] - 0.5)) > 0.0).astype(np.float32) for h in d_heads) / 6.0
    ).astype(np.float32)
    regime_adx = df_feat["reg_adx_14"].to_numpy(dtype=np.float32) if "reg_adx_14" in df_feat else np.full(n, 999.0, dtype=np.float32)
    regime_ker = np.abs(df_feat["reg_ker_20"].to_numpy(dtype=np.float32)) if "reg_ker_20" in df_feat else np.full(n, 999.0, dtype=np.float32)
    regime_chop = (regime_adx < float(getattr(config, "CHOP_ADX_MAX", 14.0))) & (regime_ker < float(getattr(config, "CHOP_KER_MAX", 0.18)))

    out = pd.DataFrame(
        {
            "boss_prob": boss_prob,
            "p_buy": p_buy,
            "p_sell": p_sell,
            "dir_alpha": alpha,
            "alpha_edge": alpha_edge,
            "dir_defense": dir_probs["dir_defense"],
            "dir_portfolio": dir_probs["dir_portfolio"],
            "side": side,
            "head_agree_ratio": agree_ratio,
            "regime_chop": regime_chop,
            **{h: head_probs[h] for h in HEAD_SPECS},
        },
        index=df_feat.index,
    )
    return out
