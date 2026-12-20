# ============================================================
#   AI Gold Empire - Strictly Causal Smart Money Concepts (SMC)
#   Exact parity with GOLD BOT HYBRID/smc_features.py,
#   accelerated with Numba @njit so 500k M1 bars run in <0.5s.
#   ZERO future leakage: pivots confirm strictly at confirm_idx = p + size.
# ============================================================

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:  # graceful fallback if numba absent on minimal VPS
    def njit(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap


@njit
def _detect_swing_points_numba(highs: np.ndarray, lows: np.ndarray, size: int):
    n = len(highs)
    sh = np.zeros(n, dtype=np.int8)
    sl = np.zeros(n, dtype=np.int8)
    sh_prices = np.full(n, np.nan, dtype=np.float64)
    sl_prices = np.full(n, np.nan, dtype=np.float64)

    for confirm_idx in range(2 * size, n):
        p = confirm_idx - size
        hp = highs[p]
        lp = lows[p]

        if hp > highs[p - 1] and hp > highs[p + 1]:
            is_max = True
            for k in range(p - size, confirm_idx + 1):
                if highs[k] > hp:
                    is_max = False
                    break
            if is_max:
                sh[confirm_idx] = 1
                sh_prices[confirm_idx] = hp

        if lp < lows[p - 1] and lp < lows[p + 1]:
            is_min = True
            for k in range(p - size, confirm_idx + 1):
                if lows[k] < lp:
                    is_min = False
                    break
            if is_min:
                sl[confirm_idx] = 1
                sl_prices[confirm_idx] = lp

    return sh, sl, sh_prices, sl_prices


@njit
def _structure_and_bos_numba(
    closes: np.ndarray,
    sh_flags: np.ndarray,
    sl_flags: np.ndarray,
    sh_prices: np.ndarray,
    sl_prices: np.ndarray,
):
    n = len(closes)
    hh = np.zeros(n, dtype=np.int8)
    hl = np.zeros(n, dtype=np.int8)
    lh = np.zeros(n, dtype=np.int8)
    ll = np.zeros(n, dtype=np.int8)

    trend = np.zeros(n, dtype=np.int8)
    bull_bos = np.zeros(n, dtype=np.int8)
    bull_choch = np.zeros(n, dtype=np.int8)
    bear_bos = np.zeros(n, dtype=np.int8)
    bear_choch = np.zeros(n, dtype=np.int8)

    last_sh_val = np.full(n, np.nan, dtype=np.float64)
    last_sl_val = np.full(n, np.nan, dtype=np.float64)

    prev_sh = np.nan
    prev_sl = np.nan
    last_sh = np.nan
    last_sl = np.nan
    sh_cross = False
    sl_cross = False
    cur_trend = 0

    for i in range(n):
        if sh_flags[i] == 1:
            cur = sh_prices[i]
            if not np.isnan(prev_sh):
                if cur > prev_sh:
                    hh[i] = 1
                else:
                    lh[i] = 1
            prev_sh = cur
            last_sh = cur
            sh_cross = False

        if sl_flags[i] == 1:
            cur = sl_prices[i]
            if not np.isnan(prev_sl):
                if cur > prev_sl:
                    hl[i] = 1
                else:
                    ll[i] = 1
            prev_sl = cur
            last_sl = cur
            sl_cross = False

        if i > 0:
            if (not np.isnan(last_sh)) and (not sh_cross) and closes[i - 1] <= last_sh and closes[i] > last_sh:
                if cur_trend == 1:
                    bull_bos[i] = 1
                else:
                    bull_choch[i] = 1
                cur_trend = 1
                sh_cross = True

            if (not np.isnan(last_sl)) and (not sl_cross) and closes[i - 1] >= last_sl and closes[i] < last_sl:
                if cur_trend == -1:
                    bear_bos[i] = 1
                else:
                    bear_choch[i] = 1
                cur_trend = -1
                sl_cross = True

        trend[i] = cur_trend
        last_sh_val[i] = last_sh
        last_sl_val[i] = last_sl

    return hh, hl, lh, ll, trend, bull_bos, bull_choch, bear_bos, bear_choch, last_sh_val, last_sl_val


@njit
def _bars_since_event(flags: np.ndarray, cap: int = 120) -> np.ndarray:
    n = len(flags)
    out = np.full(n, cap, dtype=np.float32)
    cnt = cap
    for i in range(n):
        if flags[i] == 1:
            cnt = 0
        elif cnt < cap:
            cnt += 1
        out[i] = cnt
    return out


def compute_smc_features(
    df: pd.DataFrame,
    atr_14: np.ndarray | None = None,
    swing_size: int = 50,
    internal_size: int = 5,
) -> pd.DataFrame:
    """
    Computes strictly causal SMC features aligned to bar confirmation index.
    """
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)

    if atr_14 is None:
        prev_c = df["close"].shift(1)
        tr = np.maximum(
            highs - lows,
            np.maximum(np.abs(highs - prev_c.to_numpy(dtype=np.float64)), np.abs(lows - prev_c.to_numpy(dtype=np.float64))),
        )
        atr = pd.Series(tr, index=df.index).rolling(14).mean().to_numpy(dtype=np.float64)
    else:
        atr = np.asarray(atr_14, dtype=np.float64)

    atr_safe = np.where(np.isfinite(atr) & (atr > 1e-6), atr, np.nan)

    sh_f, sl_f, sh_p, sl_p = _detect_swing_points_numba(highs, lows, swing_size)
    ih_f, il_f, ih_p, il_p = _detect_swing_points_numba(highs, lows, internal_size)

    hh, hl, lh, ll, s_trend, b_bos, b_choch, br_bos, br_choch, last_sh, last_sl = _structure_and_bos_numba(
        closes, sh_f, sl_f, sh_p, sl_p
    )
    _, _, _, _, i_trend, ib_bos, ib_choch, ibr_bos, ibr_choch, _, _ = _structure_and_bos_numba(
        closes, ih_f, il_f, ih_p, il_p
    )

    # Fair Value Gaps (causal 3-bar pattern)
    high_s = df["high"]
    low_s = df["low"]
    close_s = df["close"]
    bf = (low_s > high_s.shift(2)).astype(np.int8)
    brf = (high_s < low_s.shift(2)).astype(np.int8)
    bf_sz = np.where(bf == 1, (low_s - high_s.shift(2)) / np.where(np.isfinite(atr_safe), atr_safe, 1.0), 0.0)
    brf_sz = np.where(brf == 1, (low_s.shift(2) - high_s) / np.where(np.isfinite(atr_safe), atr_safe, 1.0), 0.0)

    bf_top = low_s.where(bf == 1).ffill()
    bf_bot = high_s.shift(2).where(bf == 1).ffill()
    bf_act = ((close_s >= bf_bot) & (close_s <= bf_top)).astype(np.int8)
    bf_dist = ((close_s - bf_top) / np.where(np.isfinite(atr_safe), atr_safe, 1.0)).clip(-10, 10)

    brf_top = low_s.shift(2).where(brf == 1).ffill()
    brf_bot = high_s.where(brf == 1).ffill()
    brf_act = ((close_s >= brf_bot) & (close_s <= brf_top)).astype(np.int8)
    brf_dist = ((brf_bot - close_s) / np.where(np.isfinite(atr_safe), atr_safe, 1.0)).clip(-10, 10)

    # Premium / Discount / Equilibrium (200-bar rolling range)
    r_high = high_s.rolling(200).max()
    r_low = low_s.rolling(200).min()
    rng = (r_high - r_low).replace(0, np.nan)
    pos = ((close_s - r_low) / rng).clip(0.0, 1.0)
    premium = (pos > 0.618).astype(np.int8)
    equilibrium = ((pos >= 0.45) & (pos <= 0.55)).astype(np.int8)
    discount = (pos < 0.382).astype(np.int8)

    # Equal Highs / Lows (liquidity pools) + sweep detection (causal wick sweep & reclaim)
    sh_ser = pd.Series(sh_p, index=df.index)
    sl_ser = pd.Series(sl_p, index=df.index)
    prev_sh = sh_ser.ffill().shift(1)
    prev_sl = sl_ser.ffill().shift(1)
    atr_ser = pd.Series(atr_safe, index=df.index)

    eqh = ((sh_f == 1) & ((sh_ser - prev_sh).abs() < 0.15 * atr_ser)).astype(np.int8)
    eql = ((sl_f == 1) & ((sl_ser - prev_sl).abs() < 0.15 * atr_ser)).astype(np.int8)

    last_sh_ser = pd.Series(last_sh, index=df.index)
    last_sl_ser = pd.Series(last_sl, index=df.index)
    eqh_sweep = ((high_s > last_sh_ser) & (close_s < last_sh_ser)).astype(np.int8)
    eql_sweep = ((low_s < last_sl_ser) & (close_s > last_sl_ser)).astype(np.int8)

    # Recent BOS/CHoCH/sweep ages (continuous signal decay so trees see active context!)
    out = pd.DataFrame(
        {
            "smc_swing_trend": s_trend.astype(np.float32),
            "smc_internal_trend": i_trend.astype(np.float32),
            "smc_trend_confluence": ((s_trend == i_trend) & (s_trend != 0)).astype(np.float32),
            "smc_hh": hh.astype(np.float32),
            "smc_hl": hl.astype(np.float32),
            "smc_lh": lh.astype(np.float32),
            "smc_ll": ll.astype(np.float32),
            "smc_bull_bos": b_bos.astype(np.float32),
            "smc_bull_choch": b_choch.astype(np.float32),
            "smc_bear_bos": br_bos.astype(np.float32),
            "smc_bear_choch": br_choch.astype(np.float32),
            "smc_internal_bull_bos": ib_bos.astype(np.float32),
            "smc_internal_bull_choch": ib_choch.astype(np.float32),
            "smc_internal_bear_bos": ibr_bos.astype(np.float32),
            "smc_internal_bear_choch": ibr_choch.astype(np.float32),
            "smc_bull_bos_age": _bars_since_event(b_bos, 120),
            "smc_bear_bos_age": _bars_since_event(br_bos, 120),
            "smc_bull_choch_age": _bars_since_event(b_choch, 120),
            "smc_bear_choch_age": _bars_since_event(br_choch, 120),
            "smc_int_bull_bos_age": _bars_since_event(ib_bos, 60),
            "smc_int_bear_bos_age": _bars_since_event(ibr_bos, 60),
            "smc_bull_fvg": bf.to_numpy(dtype=np.float32),
            "smc_bear_fvg": brf.to_numpy(dtype=np.float32),
            "smc_bull_fvg_size": bf_sz.astype(np.float32),
            "smc_bear_fvg_size": brf_sz.astype(np.float32),
            "smc_bull_fvg_active": bf_act.to_numpy(dtype=np.float32),
            "smc_bear_fvg_active": brf_act.to_numpy(dtype=np.float32),
            "smc_bull_fvg_dist": bf_dist.to_numpy(dtype=np.float32),
            "smc_bear_fvg_dist": brf_dist.to_numpy(dtype=np.float32),
            "smc_bull_fvg_age": _bars_since_event(bf.to_numpy(dtype=np.int8), 60),
            "smc_bear_fvg_age": _bars_since_event(brf.to_numpy(dtype=np.int8), 60),
            "smc_premium": premium.to_numpy(dtype=np.float32),
            "smc_equilibrium": equilibrium.to_numpy(dtype=np.float32),
            "smc_discount": discount.to_numpy(dtype=np.float32),
            "smc_price_pos": pos.to_numpy(dtype=np.float32),
            "smc_eqh": eqh.to_numpy(dtype=np.float32),
            "smc_eql": eql.to_numpy(dtype=np.float32),
            "smc_eqh_sweep": eqh_sweep.to_numpy(dtype=np.float32),
            "smc_eql_sweep": eql_sweep.to_numpy(dtype=np.float32),
            "smc_eqh_sweep_age": _bars_since_event(eqh_sweep.to_numpy(dtype=np.int8), 60),
            "smc_eql_sweep_age": _bars_since_event(eql_sweep.to_numpy(dtype=np.int8), 60),
            "smc_dist_swing_high": np.clip((closes - last_sh) / atr_safe, -20.0, 20.0).astype(np.float32),
            "smc_dist_swing_low": np.clip((closes - last_sl) / atr_safe, -20.0, 20.0).astype(np.float32),
        },
        index=df.index,
    )
    return out
