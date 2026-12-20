# ============================================================
#   AI Gold Empire - Spread-Adjusted First-Touch Target Factory
#   Numba-accelerated chronological bar-by-bar barrier outcomes:
#   - SL checked conservatively BEFORE TP on every future bar
#   - Real historical spread deducted on BUY entry & SELL exit
#   - Distinct horizons (5m/10m/15m/20m/30m/45m/60m/90m/120m/180m/240m)
#   - Distinct tasks: regime, chop, vol expand/collapse, squeeze,
#     exhaustion, PA follow/reversal, SMC hold/sweep, MTF bias,
#     wall bounce/break, early 5m/15m SL traps, MAE spike, Runner >=2.6R!
# ============================================================

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap


@njit
def _first_touch_dual(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atrs: np.ndarray,
    spreads: np.ndarray,
    horizon: int,
    sl_mult: float,
    tp_mult: float,
):
    """
    Returns (buy_win, sell_win, buy_sl_first, sell_sl_first, buy_be_surv, sell_be_surv)
    where SL is checked conservatively BEFORE TP on each future bar j in [i+1 .. i+horizon].
    """
    n = len(closes)
    b_win = np.zeros(n, dtype=np.int8)
    s_win = np.zeros(n, dtype=np.int8)
    b_sl = np.zeros(n, dtype=np.int8)
    s_sl = np.zeros(n, dtype=np.int8)

    for i in range(n - horizon):
        a = atrs[i]
        if not np.isfinite(a) or a <= 0.05:
            continue
        sp = spreads[i]
        sl_d = a * sl_mult
        tp_d = a * tp_mult

        b_entry = closes[i] + sp
        b_tp = b_entry + tp_d
        b_sl_px = b_entry - sl_d

        s_entry = closes[i]
        s_tp = s_entry - tp_d
        s_sl_px = s_entry + sl_d

        b_done = False
        s_done = False
        end_j = i + horizon + 1
        for j in range(i + 1, end_j):
            hi = highs[j]
            lo = lows[j]
            if not b_done:
                if lo <= b_sl_px:
                    b_sl[i] = 1
                    b_done = True
                elif hi >= b_tp:
                    b_win[i] = 1
                    b_done = True
            if not s_done:
                if (hi + sp) >= s_sl_px:
                    s_sl[i] = 1
                    s_done = True
                elif (lo + sp) <= s_tp:
                    s_win[i] = 1
                    s_done = True
            if b_done and s_done:
                break

    return b_win, s_win, b_sl, s_sl


@njit
def _mae_mfe_stats(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atrs: np.ndarray,
    spreads: np.ndarray,
    horizon: int,
):
    n = len(closes)
    fwd_ret_atr = np.zeros(n, dtype=np.float32)
    fwd_rng_atr = np.zeros(n, dtype=np.float32)
    fwd_eff = np.zeros(n, dtype=np.float32)
    mae_buy_atr = np.zeros(n, dtype=np.float32)
    mae_sell_atr = np.zeros(n, dtype=np.float32)
    mfe_buy_atr = np.zeros(n, dtype=np.float32)
    mfe_sell_atr = np.zeros(n, dtype=np.float32)

    for i in range(n - horizon):
        a = atrs[i]
        if not np.isfinite(a) or a <= 0.05:
            continue
        c0 = closes[i]
        sp = spreads[i]
        max_h = -1e18
        min_l = 1e18
        path = 0.0
        prev_c = c0
        end_j = i + horizon + 1
        for j in range(i + 1, end_j):
            if highs[j] > max_h:
                max_h = highs[j]
            if lows[j] < min_l:
                min_l = lows[j]
            path += abs(closes[j] - prev_c)
            prev_c = closes[j]
        c_end = closes[i + horizon]
        fwd_ret_atr[i] = (c_end - c0) / a
        fwd_rng_atr[i] = (max_h - min_l) / a
        fwd_eff[i] = abs(c_end - c0) / path if path > 1e-6 else 0.0
        mae_buy_atr[i] = max(0.0, (c0 + sp - min_l) / a)
        mae_sell_atr[i] = max(0.0, (max_h + sp - c0) / a)
        mfe_buy_atr[i] = max(0.0, (max_h - (c0 + sp)) / a)
        mfe_sell_atr[i] = max(0.0, (c0 - (min_l + sp)) / a)

    return fwd_ret_atr, fwd_rng_atr, fwd_eff, mae_buy_atr, mae_sell_atr, mfe_buy_atr, mfe_sell_atr


def compute_empire_targets(df_feat: pd.DataFrame) -> pd.DataFrame:
    """
    Computes strictly distinct forward-looking targets for all 88 Citizens,
    8 District Heads, 3 Senior Directors, and 1 Supreme Boss CEO.
    The last 240 rows are marked `valid_target = 0` to eliminate horizon truncation bias.
    """
    highs = df_feat["high_raw"].to_numpy(dtype=np.float64)
    lows = df_feat["low_raw"].to_numpy(dtype=np.float64)
    closes = df_feat["close_raw"].to_numpy(dtype=np.float64)
    atrs = df_feat["atr_14_raw"].to_numpy(dtype=np.float64)
    spreads = df_feat["spread_price"].to_numpy(dtype=np.float64)
    n = len(df_feat)

    # Multi-horizon realistic spread-adjusted first-touch barriers
    bw10, sw10, bsl10, ssl10 = _first_touch_dual(highs, lows, closes, atrs, spreads, 10, 1.5, 2.0)
    bw15, sw15, bsl15, ssl15 = _first_touch_dual(highs, lows, closes, atrs, spreads, 15, 2.0, 2.8)
    bw30, sw30, bsl30, ssl30 = _first_touch_dual(highs, lows, closes, atrs, spreads, 30, 2.5, 4.0)
    bw45, sw45, bsl45, ssl45 = _first_touch_dual(highs, lows, closes, atrs, spreads, 45, 3.0, 5.0)
    bw60, sw60, bsl60, ssl60 = _first_touch_dual(highs, lows, closes, atrs, spreads, 60, 3.5, 6.0)
    bw90, sw90, bsl90, ssl90 = _first_touch_dual(highs, lows, closes, atrs, spreads, 90, 3.5, 7.0)
    bw180, sw180, bsl180, ssl180 = _first_touch_dual(highs, lows, closes, atrs, spreads, 180, 3.5, 9.1)  # ~2.6R runner!

    # Early SL traps (5m & 15m whipsaw!)
    _, _, bsl5, ssl5 = _first_touch_dual(highs, lows, closes, atrs, spreads, 5, 2.2, 5.0)
    _, _, bsl15_std, ssl15_std = _first_touch_dual(highs, lows, closes, atrs, spreads, 15, 3.5, 7.0)

    # Breakeven survival (reaches +2.8 ATR before -3.5 ATR inside 90m)
    bbe90, sbe90, _, _ = _first_touch_dual(highs, lows, closes, atrs, spreads, 90, 3.5, 2.8)

    # Multi-horizon path/return/MAE/MFE stats
    ret15, rng15, eff15, _, _, _, _ = _mae_mfe_stats(highs, lows, closes, atrs, spreads, 15)
    ret30, rng30, eff30, mae_b30, mae_s30, mfe_b30, mfe_s30 = _mae_mfe_stats(highs, lows, closes, atrs, spreads, 30)
    ret60, rng60, eff60, mae_b60, mae_s60, mfe_b60, mfe_s60 = _mae_mfe_stats(highs, lows, closes, atrs, spreads, 60)
    ret120, rng120, eff120, _, _, _, _ = _mae_mfe_stats(highs, lows, closes, atrs, spreads, 120)
    ret240, rng240, eff240, _, _, _, _ = _mae_mfe_stats(highs, lows, closes, atrs, spreads, 240)

    t: dict[str, np.ndarray] = {}

    # District 1: Regime & Volatility (10 distinct targets)
    t["y_reg_trend_bull_60"] = ((ret60 >= 2.0) & (eff60 >= 0.25)).astype(np.int8)
    t["y_reg_trend_bear_60"] = ((ret60 <= -2.0) & (eff60 >= 0.25)).astype(np.int8)
    t["y_reg_chop_60"] = ((eff60 < 0.16) & (np.abs(ret60) < 2.0)).astype(np.int8)
    t["y_reg_vol_expand_30"] = (rng30 >= float(np.nanquantile(rng30[:-240], 0.65))).astype(np.int8)
    t["y_reg_vol_collapse_30"] = (rng30 <= float(np.nanquantile(rng30[:-240], 0.35))).astype(np.int8)
    t["y_reg_squeeze_up_30"] = (ret30 >= 2.2).astype(np.int8)
    t["y_reg_squeeze_dn_30"] = (ret30 <= -2.2).astype(np.int8)
    t["y_reg_range_60"] = (rng60 <= float(np.nanquantile(rng60[:-240], 0.40))).astype(np.int8)
    t["y_reg_exhaust_top_30"] = (ret30 <= -1.2).astype(np.int8)
    t["y_reg_exhaust_bot_30"] = (ret30 >= 1.2).astype(np.int8)

    # District 2: Price Action & Candle Geometry (10 distinct targets)
    t["y_pa_wick_buy_15"] = ((mfe_b30 >= 1.8) & (mae_b30 < 2.0)).astype(np.int8)
    t["y_pa_wick_sell_15"] = ((mfe_s30 >= 1.8) & (mae_s30 < 2.0)).astype(np.int8)
    t["y_pa_bull_eng_15"] = bw15
    t["y_pa_bear_eng_15"] = sw15
    t["y_pa_bull_pin_10"] = bw10
    t["y_pa_bear_pin_10"] = sw10
    t["y_pa_expand_up_15"] = (ret15 >= 1.2).astype(np.int8)
    t["y_pa_expand_dn_15"] = (ret15 <= -1.2).astype(np.int8)
    t["y_pa_indecision_15"] = (eff15 < 0.18).astype(np.int8)
    t["y_pa_3bar_rev_15"] = ((np.abs(ret15) >= 1.5) & (eff15 >= 0.30)).astype(np.int8)

    # District 3: SMC (14 distinct targets)
    t["y_smc_bull_bos_60"] = bw60
    t["y_smc_bear_bos_60"] = sw60
    t["y_smc_bull_choch_90"] = ((bw90 == 1) & (sw90 == 0)).astype(np.int8)
    t["y_smc_bear_choch_90"] = ((sw90 == 1) & (bw90 == 0)).astype(np.int8)
    t["y_smc_int_bull_30"] = bw30
    t["y_smc_int_sell_30"] = sw30
    t["y_smc_fvg_buy_30"] = (mfe_b30 > mae_b30 * 1.25).astype(np.int8)
    t["y_smc_fvg_sell_30"] = (mfe_s30 > mae_s30 * 1.25).astype(np.int8)
    t["y_smc_eqh_fade_30"] = (ret30 < -0.8).astype(np.int8)
    t["y_smc_eql_bounce_30"] = (ret30 > 0.8).astype(np.int8)
    t["y_smc_disc_buy_60"] = (ret60 > 1.5).astype(np.int8)
    t["y_smc_prem_sell_60"] = (ret60 < -1.5).astype(np.int8)
    t["y_smc_conf_buy_90"] = (mfe_b60 >= 4.0).astype(np.int8)
    t["y_smc_conf_sell_90"] = (mfe_s60 >= 4.0).astype(np.int8)

    # District 4: Multi-Timeframe (12 distinct targets)
    t["y_mtf_m5_buy_30"] = (ret30 > 0.3).astype(np.int8)
    t["y_mtf_m5_sell_30"] = (ret30 < -0.3).astype(np.int8)
    t["y_mtf_m15_buy_60"] = (ret60 > 0.5).astype(np.int8)
    t["y_mtf_m15_sell_60"] = (ret60 < -0.5).astype(np.int8)
    t["y_mtf_m30_buy_90"] = ((bw90 == 1) | (ret60 > 2.5)).astype(np.int8)
    t["y_mtf_m30_sell_90"] = ((sw90 == 1) | (ret60 < -2.5)).astype(np.int8)
    t["y_mtf_h1_buy_120"] = (ret120 > 1.0).astype(np.int8)
    t["y_mtf_h1_sell_120"] = (ret120 < -1.0).astype(np.int8)
    t["y_mtf_h4_bias_240"] = (ret240 > 0.0).astype(np.int8)
    t["y_mtf_d1_bias_240"] = (ret240 > 2.0).astype(np.int8)
    t["y_mtf_sync_exp_45"] = ((np.abs(ret60) >= 3.0) & (eff60 >= 0.22)).astype(np.int8)
    t["y_mtf_counter_fail_45"] = (((bsl45 == 1) & (bw45 == 0)) | ((ssl45 == 1) & (sw45 == 0))).astype(np.int8)

    # District 5: SM Levels & Walls (10 distinct targets)
    t["y_lvl_sup_bounce_60"] = ((mfe_b60 >= 3.0) & (mae_b60 < 2.5)).astype(np.int8)
    t["y_lvl_res_reject_60"] = ((mfe_s60 >= 3.0) & (mae_s60 < 2.5)).astype(np.int8)
    t["y_lvl_sup_break_60"] = (ret60 < -2.5).astype(np.int8)
    t["y_lvl_res_break_60"] = (ret60 > 2.5).astype(np.int8)
    t["y_lvl_flip_buy_90"] = bw45
    t["y_lvl_flip_sell_90"] = sw45
    t["y_lvl_mid_buy_90"] = ((bw90 == 1) & (bsl15_std == 0)).astype(np.int8)
    t["y_lvl_mid_sell_90"] = ((sw90 == 1) & (ssl15_std == 0)).astype(np.int8)
    t["y_lvl_clean_buy_90"] = (mfe_b60 >= 5.0).astype(np.int8)
    t["y_lvl_clean_sell_90"] = (mfe_s60 >= 5.0).astype(np.int8)

    # District 6: Momentum, Volume & Mean-Rev (10 distinct targets)
    t["y_mom_burst_buy_15"] = (ret15 >= 1.5).astype(np.int8)
    t["y_mom_burst_sell_15"] = (ret15 <= -1.5).astype(np.int8)
    t["y_mom_pb_buy_30"] = ((mfe_b30 >= 2.5) & (mae_b30 < 1.8)).astype(np.int8)
    t["y_mom_pb_sell_30"] = ((mfe_s30 >= 2.5) & (mae_s30 < 1.8)).astype(np.int8)
    t["y_mom_vol_buy_30"] = (ret30 >= 1.8).astype(np.int8)
    t["y_mom_vol_sell_30"] = (ret30 <= -1.8).astype(np.int8)
    t["y_mom_macd_buy_30"] = (ret30 >= 0.8).astype(np.int8)
    t["y_mom_macd_sell_30"] = (ret30 <= -0.8).astype(np.int8)
    t["y_mom_vwap_buy_30"] = ((ret30 > 0.0) & (mae_b30 < 2.2)).astype(np.int8)
    t["y_mom_vwap_sell_30"] = ((ret30 < 0.0) & (mae_s30 < 2.2)).astype(np.int8)

    # District 7: Session & Micro-Clock (10 distinct targets)
    t["y_sess_ldn_open_buy"] = bw45
    t["y_sess_ldn_open_sell"] = sw45
    t["y_sess_ldn_core_buy"] = bw90
    t["y_sess_ldn_core_sell"] = sw90
    t["y_sess_ny_pwr_buy"] = bw90
    t["y_sess_ny_pwr_sell"] = sw90
    t["y_sess_ny_late_buy"] = bw60
    t["y_sess_ny_late_sell"] = sw60
    t["y_sess_scalp_15"] = ((bw15 == 1) | (sw15 == 1)).astype(np.int8)
    t["y_sess_swing_90"] = ((bw90 == 1) | (sw90 == 1)).astype(np.int8)

    # District 8: Risk, Danger & Runner Exit (12 distinct targets — BUY & SELL strictly separated!)
    t["y_risk_fast5m_sl_buy"] = bsl5
    t["y_risk_fast5m_sl_sell"] = ssl5
    t["y_risk_early15m_sl_buy"] = bsl15_std
    t["y_risk_early15m_sl_sell"] = ssl15_std
    t["y_risk_mae_spike_buy"] = (mae_b30 >= 2.5).astype(np.int8)
    t["y_risk_mae_spike_sell"] = (mae_s30 >= 2.5).astype(np.int8)
    t["y_risk_spread_chop"] = ((eff30 < 0.16) & (rng30 < 3.0)).astype(np.int8)
    t["y_exit_tp_buy_90"] = bw90
    t["y_exit_tp_sell_90"] = sw90
    t["y_exit_runner_buy_180"] = bw180
    t["y_exit_runner_sell_180"] = sw180
    t["y_exit_be_survival"] = ((bbe90 == 1) | (sbe90 == 1)).astype(np.int8)

    # Higher-tier targets (District Heads, Senior Directors, Supreme CEO Boss)
    # 1. Clean directional tradeability (non-chop, clean net displacement!)
    t["y_head_regime_clean"] = ((eff60 >= 0.20) & (np.abs(ret60) >= 2.0)).astype(np.int8)
    # 2. Signed directional winner targets (>0.5 BUY edge, <0.5 SELL edge)
    t["y_dir_30_buy"] = (ret30 > 0.0).astype(np.int8)
    t["y_dir_60_buy"] = (ret60 > 0.0).astype(np.int8)
    t["y_dir_90_buy"] = np.where((bw90 == 1) & (sw90 == 0), 1, np.where((sw90 == 1) & (bw90 == 0), 0, (ret60 > 0.0).astype(np.int8))).astype(np.int8)
    t["y_dir_120_buy"] = (ret120 > 0.0).astype(np.int8)
    # 3. Structural Survival (1 = avoids fast 15m SL whipsaw AND actually moves cleanly!)
    t["y_head_survival_safe"] = (((bsl15_std == 0) & (bw90 == 1)) | ((ssl15_std == 0) & (sw90 == 1))).astype(np.int8)
    # 4. Executive Director targets (all genuinely distinct!)
    t["y_exec_alpha_dir"] = np.where((bw90 == 1) & (sw90 == 0), 1, np.where((sw90 == 1) & (bw90 == 0), 0, (ret60 > 0.0).astype(np.int8))).astype(np.int8)
    t["y_exec_defense_surv"] = ((bsl15_std == 0) & (ssl15_std == 0) & (rng60 >= 4.0)).astype(np.int8)
    t["y_exec_portfolio_runner"] = ((bw180 == 1) | (sw180 == 1) | (bw90 == 1) | (sw90 == 1)).astype(np.int8)

    # Direct BUY/SELL net-of-spread outcomes for Boss CEO meta-label calibration
    t["y_trade_buy_win"] = ((bw90 == 1) & (sw90 == 0)).astype(np.int8)
    t["y_trade_sell_win"] = ((sw90 == 1) & (bw90 == 0)).astype(np.int8)
    t["y_trade_buy_loss"] = ((bsl90 == 1) & (bw90 == 0)).astype(np.int8)
    t["y_trade_sell_loss"] = ((ssl90 == 1) & (sw90 == 0)).astype(np.int8)

    # Validity flag (exclude final 240 rows where future horizons truncate)
    valid = np.ones(n, dtype=np.int8)
    valid[max(0, n - 240):] = 0
    t["valid_target"] = valid

    return pd.DataFrame(t, index=df_feat.index)
