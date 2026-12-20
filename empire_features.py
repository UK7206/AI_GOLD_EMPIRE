# ============================================================
#   AI Gold Empire - Unified Causal Multi-TF Feature Factory
#   - Computes M5/M15/M30/H1/H4/D1 indicators on NATIVE TF bars
#     and shifts strictly forward by full bar duration (+5m..+1d)
#   - Exact IST (UTC+5:30) session windows (VPS timezone immune)
#   - Rolling 60m VWAP + IST-Daily-Reset VWAP (zero train/live drift)
#   - Numba causal SMC + SM Levels v6 parity
# ============================================================

import numpy as np
import pandas as pd

import config
from smc_features import compute_smc_features
from sm_levels_hybrid import compute_sm_levels_series, _df_to_epoch_arrays

IST_OFFSET_SEC = 19800  # +05:30 exact (IST has no DST)

TF_DURATION_SEC = {
    "M5": 300,
    "M15": 900,
    "M30": 1800,
    "H1": 3600,
    "H4": 14400,
    "D1": 86400,
}


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_c = close.shift(1)
    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return pd.Series(np.where(loss == 0.0, np.where(gain > 0.0, 100.0, 50.0), rsi), index=close.index)


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    ph = high.shift(1)
    pl = low.shift(1)
    pc = close.shift(1)
    up = high - ph
    dn = pl - low
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=high.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=high.index)
    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    alpha = 1.0 / period
    atr_w = tr.ewm(alpha=alpha, adjust=False).mean().replace(0.0, np.nan)
    pdi = 100.0 * (pdm.ewm(alpha=alpha, adjust=False).mean() / atr_w)
    mdi = 100.0 * (mdm.ewm(alpha=alpha, adjust=False).mean() / atr_w)
    dx = 100.0 * ((pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan))
    return dx.ewm(alpha=alpha, adjust=False).mean().fillna(0.0)


def _compute_native_htf_features(df_tf: pd.DataFrame, tf: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Computes indicators strictly on NATIVE higher-TF bars; returns close_epochs & arrays."""
    t_s, o, h, l, c = _df_to_epoch_arrays(df_tf)
    close_s = df_tf["close"]
    high_s = df_tf["high"]
    low_s = df_tf["low"]
    open_s = df_tf["open"]

    atr14 = _atr(high_s, low_s, close_s, 14)
    atr_safe = atr14.replace(0.0, np.nan).ffill().fillna(1.0)
    ema20 = _ema(close_s, 20)
    ema50 = _ema(close_s, 50)
    ema200 = _ema(close_s, 200) if tf in ("M5", "M15", "M30", "H1") else ema50
    rsi14 = _rsi(close_s, 14).fillna(50.0)

    prefix = tf.lower()
    feats = {
        f"mtf_{prefix}_rsi": rsi14.to_numpy(dtype=np.float32),
        f"mtf_{prefix}_ema20_dist": ((close_s - ema20) / atr_safe).clip(-10, 10).to_numpy(dtype=np.float32),
        f"mtf_{prefix}_ema50_dist": ((close_s - ema50) / atr_safe).clip(-10, 10).to_numpy(dtype=np.float32),
        f"mtf_{prefix}_ema200_dist": ((close_s - ema200) / atr_safe).clip(-12, 12).to_numpy(dtype=np.float32),
        f"mtf_{prefix}_ema_slope": ((ema20 - ema20.shift(3)) / atr_safe).clip(-8, 8).to_numpy(dtype=np.float32),
        f"mtf_{prefix}_body_atr": ((close_s - open_s) / atr_safe).clip(-6, 6).to_numpy(dtype=np.float32),
        f"mtf_{prefix}_ret1": ((close_s - close_s.shift(1)) / atr_safe).clip(-6, 6).to_numpy(dtype=np.float32),
        f"mtf_{prefix}_atr_ratio": (atr14 / atr14.rolling(20).mean().replace(0.0, np.nan)).clip(0.2, 4.0).to_numpy(dtype=np.float32),
        f"mtf_{prefix}_trend": np.where(ema20 > ema50, 1.0, np.where(ema20 < ema50, -1.0, 0.0)).astype(np.float32),
    }
    close_epochs = t_s + TF_DURATION_SEC[tf]
    return close_epochs, feats


def _daily_reset_vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray, vol: np.ndarray, ist_day: np.ndarray) -> np.ndarray:
    """Exact IST-midnight reset VWAP — identical in training and live inference."""
    n = len(close)
    out = np.empty(n, dtype=np.float64)
    cum_pv = 0.0
    cum_v = 0.0
    prev_day = -1
    for i in range(n):
        d = ist_day[i]
        if d != prev_day:
            cum_pv = 0.0
            cum_v = 0.0
            prev_day = d
        tp = (high[i] + low[i] + close[i]) / 3.0
        v = float(vol[i]) if vol[i] > 0 else 1.0
        cum_pv += tp * v
        cum_v += v
        out[i] = cum_pv / cum_v if cum_v > 0 else close[i]
    return out


def compute_empire_features(
    frames: dict[str, pd.DataFrame],
    trim_start: str | None = None,
    trim_end: str | None = None,
) -> pd.DataFrame:
    """
    Computes the complete, strictly causal multi-timeframe feature matrix on M1 bars.
    `frames` must contain native DataFrames for keys: M1, M5, M15, M30, H1, H4, D1.
    Returns DataFrame indexed by M1 bar open time with float32 features + helper cols
    (`close_raw`, `high_raw`, `low_raw`, `atr_14_raw`, `spread_price`).
    """
    df_m1 = frames["M1"]
    open_s = df_m1["open"].astype(np.float64)
    high_s = df_m1["high"].astype(np.float64)
    low_s = df_m1["low"].astype(np.float64)
    close_s = df_m1["close"].astype(np.float64)
    vol_s = df_m1["volume"].astype(np.float64).clip(lower=0.0)
    pt_val = float(getattr(config, "POINT_VALUE_GOLD", 0.001))
    spread_raw = df_m1["spread"].astype(np.float64) if "spread" in df_m1.columns else pd.Series(240.0, index=df_m1.index)
    # Handle spread already in price units vs Exness integer points (> 5 -> multiply by 0.001)
    spread_price = np.where(spread_raw.to_numpy() > 5.0, spread_raw.to_numpy() * pt_val, spread_raw.to_numpy())
    spread_price = np.clip(spread_price, 0.05, 5.0)

    t_m1, _, h_arr, l_arr, c_arr = _df_to_epoch_arrays(df_m1)
    m1_close_t = t_m1 + 60

    data: dict[str, np.ndarray | pd.Series] = {}

    # Keep raw OHLC/ATR/spread for backtesting & targets (never passed as raw price features!)
    atr_14 = _atr(high_s, low_s, close_s, 14)
    atr_7 = _atr(high_s, low_s, close_s, 7)
    atr_safe = atr_14.replace(0.0, np.nan).ffill().fillna(1.0)
    atr_safe_arr = atr_safe.to_numpy(dtype=np.float64)

    data["open_raw"] = open_s.to_numpy(dtype=np.float64)
    data["high_raw"] = h_arr
    data["low_raw"] = l_arr
    data["close_raw"] = c_arr
    data["atr_14_raw"] = atr_safe_arr
    data["spread_price"] = spread_price

    # --- District 1: Regime & Volatility ---
    ema_8 = _ema(close_s, 8)
    ema_21 = _ema(close_s, 21)
    ema_50 = _ema(close_s, 50)
    ema_200 = _ema(close_s, 200)
    ema_500 = _ema(close_s, 500)

    atr_ma50 = atr_14.rolling(50).mean().replace(0.0, np.nan).ffill().fillna(atr_safe)
    atr_pct_rank = atr_14.rolling(240).rank(pct=True).fillna(0.5)
    bb_mid = close_s.rolling(20).mean()
    bb_std = close_s.rolling(20).std().fillna(0.0)
    bb_width_raw = 4.0 * bb_std
    bb_width = bb_width_raw / atr_safe
    bb_width_p20 = bb_width.rolling(240).quantile(0.25).fillna(bb_width)
    bb_pct = ((close_s - (bb_mid - 2.0 * bb_std)) / bb_width_raw.replace(0.0, np.nan)).fillna(0.5).clip(-0.5, 1.5)
    adx_14 = _adx(high_s, low_s, close_s, 14)
    # Kaufman Efficiency Ratio (20 & 60 bars): 1=clean trend, 0=pure chop
    net_20 = (close_s - close_s.shift(20)).abs()
    path_20 = close_s.diff().abs().rolling(20).sum().replace(0.0, np.nan)
    ker_20 = (net_20 / path_20).fillna(0.0).clip(0.0, 1.0)
    net_60 = (close_s - close_s.shift(60)).abs()
    path_60 = close_s.diff().abs().rolling(60).sum().replace(0.0, np.nan)
    ker_60 = (net_60 / path_60).fillna(0.0).clip(0.0, 1.0)

    ema_8_21_diff = ((ema_8 - ema_21) / atr_safe).clip(-10, 10)
    ema_21_50_diff = ((ema_21 - ema_50) / atr_safe).clip(-12, 12)
    price_vs_ema50 = ((close_s - ema_50) / atr_safe).clip(-15, 15)
    price_vs_ema200 = ((close_s - ema_200) / atr_safe).clip(-20, 20)
    price_vs_ema500 = ((close_s - ema_500) / atr_safe).clip(-25, 25)
    ema50_slope = ((ema_50 - ema_50.shift(10)) / atr_safe).clip(-8, 8)
    ema200_slope = ((ema_200 - ema_200.shift(20)) / atr_safe).clip(-8, 8)
    atr_ratio_7_14 = (atr_7 / atr_safe).clip(0.2, 4.0)
    atr_ratio_14_50 = (atr_14 / atr_ma50).clip(0.2, 4.0)
    atr_pct_price = (atr_14 / close_s.replace(0.0, np.nan) * 100.0).fillna(0.0).clip(0.0, 5.0)
    bb_squeeze_flag = (bb_width <= bb_width_p20).astype(np.float32)

    data["reg_ema_8_21_diff"] = ema_8_21_diff.to_numpy(dtype=np.float32)
    data["reg_ema_21_50_diff"] = ema_21_50_diff.to_numpy(dtype=np.float32)
    data["reg_price_vs_ema50"] = price_vs_ema50.to_numpy(dtype=np.float32)
    data["reg_price_vs_ema200"] = price_vs_ema200.to_numpy(dtype=np.float32)
    data["reg_price_vs_ema500"] = price_vs_ema500.to_numpy(dtype=np.float32)
    data["reg_ema50_slope"] = ema50_slope.to_numpy(dtype=np.float32)
    data["reg_ema200_slope"] = ema200_slope.to_numpy(dtype=np.float32)
    data["reg_adx_14"] = adx_14.to_numpy(dtype=np.float32)
    data["reg_ker_20"] = ker_20.to_numpy(dtype=np.float32)
    data["reg_ker_60"] = ker_60.to_numpy(dtype=np.float32)
    data["reg_bb_width"] = bb_width.clip(0.0, 15.0).to_numpy(dtype=np.float32)
    data["reg_bb_pct"] = bb_pct.to_numpy(dtype=np.float32)
    data["reg_bb_squeeze"] = bb_squeeze_flag.to_numpy(dtype=np.float32)
    data["reg_atr_ratio_7_14"] = atr_ratio_7_14.to_numpy(dtype=np.float32)
    data["reg_atr_ratio_14_50"] = atr_ratio_14_50.to_numpy(dtype=np.float32)
    data["reg_atr_pct_rank"] = atr_pct_rank.to_numpy(dtype=np.float32)
    data["reg_atr_pct_price"] = atr_pct_price.to_numpy(dtype=np.float32)
    data["reg_dist_ema200_abs"] = price_vs_ema200.abs().to_numpy(dtype=np.float32)
    data["reg_range_20_atr"] = ((high_s.rolling(20).max() - low_s.rolling(20).min()) / atr_safe).clip(0.0, 20.0).to_numpy(dtype=np.float32)
    data["reg_range_60_atr"] = ((high_s.rolling(60).max() - low_s.rolling(60).min()) / atr_safe).clip(0.0, 30.0).to_numpy(dtype=np.float32)

    # --- District 2: Price Action & Candle Geometry ---
    raw_body = close_s - open_s
    abs_body = raw_body.abs()
    rng_bar = (high_s - low_s).replace(0.0, np.nan)
    upper_wick = high_s - pd.concat([open_s, close_s], axis=1).max(axis=1)
    lower_wick = pd.concat([open_s, close_s], axis=1).min(axis=1) - low_s
    body_atr = (raw_body / atr_safe).clip(-6, 6)
    abs_body_atr = (abs_body / atr_safe).clip(0, 6)
    uwick_atr = (upper_wick / atr_safe).clip(0, 6)
    lwick_atr = (lower_wick / atr_safe).clip(0, 6)
    uwick_ratio = (upper_wick / rng_bar).fillna(0.0).clip(0, 1)
    lwick_ratio = (lower_wick / rng_bar).fillna(0.0).clip(0, 1)
    body_ratio = (abs_body / rng_bar).fillna(0.0).clip(0, 1)
    close_loc = ((close_s - low_s) / rng_bar).fillna(0.5).clip(0, 1)

    bull_engulf = ((raw_body > 0) & (raw_body.shift(1) < 0) & (close_s > open_s.shift(1)) & (open_s <= close_s.shift(1))).astype(np.float32)
    bear_engulf = ((raw_body < 0) & (raw_body.shift(1) > 0) & (close_s < open_s.shift(1)) & (open_s >= close_s.shift(1))).astype(np.float32)
    bull_pin = ((lower_wick > abs_body * 1.8) & (upper_wick < abs_body * 1.2) & (lwick_ratio > 0.5)).astype(np.float32)
    bear_pin = ((upper_wick > abs_body * 1.8) & (lower_wick < abs_body * 1.2) & (uwick_ratio > 0.5)).astype(np.float32)
    doji = (body_ratio < 0.15).astype(np.float32)
    bar_3_rev_up = ((close_s > high_s.shift(1)) & (close_s.shift(1) < close_s.shift(2)) & (low_s.shift(1) <= low_s.shift(2))).astype(np.float32)
    bar_3_rev_dn = ((close_s < low_s.shift(1)) & (close_s.shift(1) > close_s.shift(2)) & (high_s.shift(1) >= high_s.shift(2))).astype(np.float32)

    data["pa_body_atr"] = body_atr.to_numpy(dtype=np.float32)
    data["pa_abs_body_atr"] = abs_body_atr.to_numpy(dtype=np.float32)
    data["pa_body_prev1_atr"] = body_atr.shift(1).fillna(0.0).to_numpy(dtype=np.float32)
    data["pa_body_prev2_atr"] = body_atr.shift(2).fillna(0.0).to_numpy(dtype=np.float32)
    data["pa_upper_wick_atr"] = uwick_atr.to_numpy(dtype=np.float32)
    data["pa_lower_wick_atr"] = lwick_atr.to_numpy(dtype=np.float32)
    data["pa_upper_wick_ratio"] = uwick_ratio.to_numpy(dtype=np.float32)
    data["pa_lower_wick_ratio"] = lwick_ratio.to_numpy(dtype=np.float32)
    data["pa_body_ratio"] = body_ratio.to_numpy(dtype=np.float32)
    data["pa_close_loc"] = close_loc.to_numpy(dtype=np.float32)
    data["pa_range_atr"] = ((high_s - low_s) / atr_safe).clip(0, 8).to_numpy(dtype=np.float32)
    data["pa_bull_engulf"] = bull_engulf.to_numpy(dtype=np.float32)
    data["pa_bear_engulf"] = bear_engulf.to_numpy(dtype=np.float32)
    data["pa_bull_pinbar"] = bull_pin.to_numpy(dtype=np.float32)
    data["pa_bear_pinbar"] = bear_pin.to_numpy(dtype=np.float32)
    data["pa_doji"] = doji.to_numpy(dtype=np.float32)
    data["pa_3bar_rev_up"] = bar_3_rev_up.to_numpy(dtype=np.float32)
    data["pa_3bar_rev_dn"] = bar_3_rev_dn.to_numpy(dtype=np.float32)
    data["pa_dist_high_5"] = ((close_s - high_s.rolling(5).max()) / atr_safe).clip(-8, 2).to_numpy(dtype=np.float32)
    data["pa_dist_low_5"] = ((close_s - low_s.rolling(5).min()) / atr_safe).clip(-2, 8).to_numpy(dtype=np.float32)
    data["pa_dist_high_20"] = ((close_s - high_s.rolling(20).max()) / atr_safe).clip(-15, 2).to_numpy(dtype=np.float32)
    data["pa_dist_low_20"] = ((close_s - low_s.rolling(20).min()) / atr_safe).clip(-2, 15).to_numpy(dtype=np.float32)
    data["pa_bull_3sum"] = ((close_s > open_s).astype(np.float32).rolling(3).sum()).fillna(0.0).to_numpy(dtype=np.float32)
    data["pa_3bar_rev_any"] = np.maximum(bar_3_rev_up.to_numpy(), bar_3_rev_dn.to_numpy()).astype(np.float32)

    # --- District 6: Momentum, Volume & Causal VWAP ---
    rsi_14 = _rsi(close_s, 14).fillna(50.0)
    rsi_7 = _rsi(close_s, 7).fillna(50.0)
    macd_line = _ema(close_s, 12) - _ema(close_s, 26)
    macd_sig = _ema(macd_line, 9)
    macd_hist = macd_line - macd_sig
    vol_ma20 = vol_s.rolling(20).mean().replace(0.0, np.nan)
    vol_ratio = (vol_s / vol_ma20).fillna(1.0).clip(0.0, 10.0)
    vol_mom = ((vol_s - vol_s.shift(3)) / vol_s.shift(3).replace(0.0, np.nan)).fillna(0.0).clip(-5.0, 5.0)
    typ_p = (high_s + low_s + close_s) / 3.0
    vwap_60 = ((typ_p * vol_s).rolling(60).sum() / vol_s.rolling(60).sum().replace(0.0, np.nan)).ffill().fillna(close_s)
    ist_epochs = t_m1 + IST_OFFSET_SEC
    ist_day = ist_epochs // 86400
    vwap_day = _daily_reset_vwap(h_arr, l_arr, c_arr, vol_s.to_numpy(dtype=np.float64), ist_day)

    data["mom_rsi_14"] = rsi_14.to_numpy(dtype=np.float32)
    data["mom_rsi_7"] = rsi_7.to_numpy(dtype=np.float32)
    data["mom_rsi_delta3"] = (rsi_7 - rsi_7.shift(3)).fillna(0.0).to_numpy(dtype=np.float32)
    data["mom_macd"] = (macd_line / atr_safe).clip(-8, 8).to_numpy(dtype=np.float32)
    data["mom_macd_sig"] = (macd_sig / atr_safe).clip(-8, 8).to_numpy(dtype=np.float32)
    data["mom_macd_hist"] = (macd_hist / atr_safe).clip(-6, 6).to_numpy(dtype=np.float32)
    data["mom_macd_hist_delta"] = ((macd_hist - macd_hist.shift(1)) / atr_safe).clip(-4, 4).to_numpy(dtype=np.float32)
    data["mom_roc_10"] = (close_s.pct_change(10) * 100.0).fillna(0.0).clip(-5, 5).to_numpy(dtype=np.float32)
    data["mom_ret_3"] = ((close_s - close_s.shift(3)) / atr_safe).clip(-8, 8).to_numpy(dtype=np.float32)
    data["mom_ret_15"] = ((close_s - close_s.shift(15)) / atr_safe).clip(-12, 12).to_numpy(dtype=np.float32)
    data["mom_ret_60"] = ((close_s - close_s.shift(60)) / atr_safe).clip(-20, 20).to_numpy(dtype=np.float32)
    data["mom_vol_ratio"] = vol_ratio.to_numpy(dtype=np.float32)
    data["mom_vol_mom"] = vol_mom.to_numpy(dtype=np.float32)
    data["mom_price_vs_vwap60"] = ((close_s - vwap_60) / atr_safe).clip(-15, 15).to_numpy(dtype=np.float32)
    data["mom_price_vs_vwap_day"] = np.clip((c_arr - vwap_day) / atr_safe_arr, -20, 20).astype(np.float32)
    data["mom_pb_buy_ctx"] = ((ema_21 > ema_50) & (close_s <= ema_8) & (close_s >= ema_50 - 0.5 * atr_safe)).astype(np.float32).to_numpy()
    data["mom_pb_sell_ctx"] = ((ema_21 < ema_50) & (close_s >= ema_8) & (close_s <= ema_50 + 0.5 * atr_safe)).astype(np.float32).to_numpy()

    # --- District 7: Exact IST Session & Micro-Clock ---
    ist_sec_in_day = ist_epochs % 86400
    hour_ist = (ist_sec_in_day // 3600).astype(np.int32)
    min_ist = ((ist_sec_in_day % 3600) // 60).astype(np.int32)
    hhmm_ist = hour_ist * 100 + min_ist
    # Epoch 0 = Thu 1970-01-01 -> weekday Mon=0..Sun=6
    dow_ist = ((ist_day + 3) % 7).astype(np.int32)

    data["sess_hour_ist"] = hour_ist.astype(np.float32)
    data["sess_dow_ist"] = dow_ist.astype(np.float32)
    data["sess_hour_sin"] = np.sin(2.0 * np.pi * (hour_ist + min_ist / 60.0) / 24.0).astype(np.float32)
    data["sess_hour_cos"] = np.cos(2.0 * np.pi * (hour_ist + min_ist / 60.0) / 24.0).astype(np.float32)
    data["sess_in_london_open"] = ((hhmm_ist >= 1300) & (hhmm_ist < 1500)).astype(np.float32)
    data["sess_in_london_core"] = ((hhmm_ist >= 1500) & (hhmm_ist < 1930)).astype(np.float32)
    data["sess_in_ny_power"] = ((hhmm_ist >= 2000) & (hhmm_ist < 2330)).astype(np.float32)
    data["sess_in_ny_late"] = ((hhmm_ist >= 30) & (hhmm_ist < 300)).astype(np.float32)
    data["sess_in_peak_alpha"] = (
        ((hhmm_ist >= 1500) & (hhmm_ist < 1930))
        | ((hhmm_ist >= 2000) & (hhmm_ist < 2330))
        | ((hhmm_ist >= 30) & (hhmm_ist < 300))
    ).astype(np.float32)

    # --- District 8: Spread, Shock & Risk Stress ---
    spread_atr = np.clip(spread_price / atr_safe_arr, 0.0, 3.0).astype(np.float32)
    data["risk_spread_pts"] = spread_price.astype(np.float32)
    data["risk_spread_atr"] = spread_atr
    data["risk_shock_up"] = (uwick_atr.to_numpy(dtype=np.float32) > 1.5).astype(np.float32)
    data["risk_shock_dn"] = (lwick_atr.to_numpy(dtype=np.float32) > 1.5).astype(np.float32)
    data["risk_range_spike"] = (((high_s - low_s) / atr_safe) > 2.2).astype(np.float32).to_numpy()
    data["risk_atr_below_min"] = (atr_safe_arr < float(getattr(config, "MIN_ATR_POINTS", 1.7))).astype(np.float32)
    data["risk_vol_spike"] = (vol_ratio.to_numpy(dtype=np.float32) > 2.0).astype(np.float32)

    # --- District 4: Native Higher Timeframe Indicators (Strictly Shifted Forward!) ---
    for tf in ("M5", "M15", "M30", "H1", "H4", "D1"):
        df_tf = frames.get(tf)
        if df_tf is None or df_tf.empty:
            continue
        tf_close_t, tf_feats = _compute_native_htf_features(df_tf, tf)
        idx_map = np.searchsorted(tf_close_t, m1_close_t, side="right") - 1
        valid = idx_map >= 0
        safe_idx = np.clip(idx_map, 0, len(tf_close_t) - 1)
        for col, arr in tf_feats.items():
            aligned = arr[safe_idx]
            if not np.all(valid):
                default_v = 50.0 if col.endswith("_rsi") else 0.0
                aligned = np.where(valid, aligned, default_v).astype(np.float32)
            data[col] = aligned

    # MTF alignment composite helpers
    data["mtf_m1_m5_sync"] = (
        np.sign(data["reg_ema_8_21_diff"]) == np.sign(data.get("mtf_m5_trend", np.zeros(len(df_m1))))
    ).astype(np.float32)
    data["mtf_h1_m5_conflict"] = (
        np.sign(data.get("mtf_h1_trend", np.zeros(len(df_m1))))
        != np.sign(data.get("mtf_m5_trend", np.zeros(len(df_m1))))
    ).astype(np.float32)
    data["mtf_htf_bull_sum"] = (
        (data.get("mtf_m5_trend", 0) > 0).astype(np.float32)
        + (data.get("mtf_m15_trend", 0) > 0).astype(np.float32)
        + (data.get("mtf_m30_trend", 0) > 0).astype(np.float32)
        + (data.get("mtf_h1_trend", 0) > 0).astype(np.float32)
        + (data.get("mtf_h4_trend", 0) > 0).astype(np.float32)
        + (data.get("mtf_d1_trend", 0) > 0).astype(np.float32)
    ) / 6.0

    # Assemble base frame
    df_out = pd.DataFrame(data, index=df_m1.index)

    # --- District 3: Strictly Causal SMC Features (Numba) ---
    smc_df = compute_smc_features(df_m1, atr_14=atr_safe_arr, swing_size=50, internal_size=5)
    # --- District 5: Strictly Causal SM Levels v6 Features ---
    sm_df = compute_sm_levels_series(
        df_m1, frames["M15"], frames["M30"], frames["H1"], frames["H4"], frames["D1"]
    )
    df_out = pd.concat([df_out, smc_df, sm_df], axis=1)

    # Clean activation flags (derived strictly from causal features!)
    df_out["act_bull_bos_recent"] = (df_out["smc_bull_bos_age"] <= 15).astype(np.float32)
    df_out["act_bear_bos_recent"] = (df_out["smc_bear_bos_age"] <= 15).astype(np.float32)
    df_out["act_bull_choch_recent"] = (df_out["smc_bull_choch_age"] <= 20).astype(np.float32)
    df_out["act_bear_choch_recent"] = (df_out["smc_bear_choch_age"] <= 20).astype(np.float32)
    df_out["act_int_bull_bos"] = (df_out["smc_int_bull_bos_age"] <= 10).astype(np.float32)
    df_out["act_int_bear_bos"] = (df_out["smc_int_bear_bos_age"] <= 10).astype(np.float32)
    df_out["act_bull_fvg_ctx"] = ((df_out["smc_bull_fvg_active"] > 0.5) | (df_out["smc_bull_fvg_age"] <= 10)).astype(np.float32)
    df_out["act_bear_fvg_ctx"] = ((df_out["smc_bear_fvg_active"] > 0.5) | (df_out["smc_bear_fvg_age"] <= 10)).astype(np.float32)
    df_out["act_eqh_sweep_ctx"] = (df_out["smc_eqh_sweep_age"] <= 12).astype(np.float32)
    df_out["act_eql_sweep_ctx"] = (df_out["smc_eql_sweep_age"] <= 12).astype(np.float32)
    df_out["act_discount"] = (df_out["smc_price_pos"] < 0.42).astype(np.float32)
    df_out["act_premium"] = (df_out["smc_price_pos"] > 0.58).astype(np.float32)
    df_out["act_squeeze"] = (df_out["reg_bb_squeeze"] > 0.5).astype(np.float32)
    df_out["act_near_sup"] = ((df_out["sm_near_sup_wall"] > 0.5) | (df_out["sm_at_sup"] > 0.5)).astype(np.float32)
    df_out["act_near_res"] = ((df_out["sm_near_res_wall"] > 0.5) | (df_out["sm_at_res"] > 0.5)).astype(np.float32)
    df_out["act_flip_sup"] = ((df_out["sm_at_flip_sup"] > 0.5) | (df_out["sm_dist_sup_flip_atr"] <= 1.0)).astype(np.float32)
    df_out["act_flip_res"] = ((df_out["sm_at_flip_res"] > 0.5) | (df_out["sm_dist_res_flip_atr"] <= 1.0)).astype(np.float32)
    df_out["act_mid_buy"] = ((df_out["sm_at_mid_buy"] > 0.5) | (df_out["sm_mid_conf"] >= 1.0)).astype(np.float32)
    df_out["act_mid_sell"] = ((df_out["sm_at_mid_sell"] > 0.5) | (df_out["sm_mid_conf"] >= 1.0)).astype(np.float32)
    df_out["act_vol_surge"] = (df_out["mom_vol_ratio"] >= 1.35).astype(np.float32)
    df_out["act_mom_burst_up"] = (df_out["mom_ret_3"] >= 0.75).astype(np.float32)
    df_out["act_mom_burst_dn"] = (df_out["mom_ret_3"] <= -0.75).astype(np.float32)
    df_out["act_lower_wick"] = (df_out["pa_lower_wick_ratio"] >= 0.35).astype(np.float32)
    df_out["act_upper_wick"] = (df_out["pa_upper_wick_ratio"] >= 0.35).astype(np.float32)
    df_out["act_body_up"] = (df_out["pa_body_atr"] >= 0.55).astype(np.float32)
    df_out["act_body_dn"] = (df_out["pa_body_atr"] <= -0.55).astype(np.float32)

    # Trim warm-up / end dates cleanly
    if trim_start is not None:
        df_out = df_out.loc[pd.Timestamp(trim_start):]
    if trim_end is not None:
        end_ts = pd.Timestamp(trim_end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        df_out = df_out.loc[:end_ts]

    # Replace inf/nan safely on feature columns only
    raw_cols = {"open_raw", "high_raw", "low_raw", "close_raw", "atr_14_raw", "spread_price"}
    feat_cols = [c for c in df_out.columns if c not in raw_cols]
    df_out[feat_cols] = df_out[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    return df_out
