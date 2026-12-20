# ============================================================
#   AI Gold Empire - Declarative 100-Model Hierarchy Registry
#   EXACTLY 100 dedicated AI models:
#     Tier 1: 88 Micro-Specialist Citizens (8 Districts)
#     Tier 2:  8 District Heads
#     Tier 3:  3 Senior Executive Directors
#     Tier 4:  1 Supreme Boss CEO Meta-Judge
#   Every Citizen has its OWN domain feature slice (`features`),
#   OWN target (`target`), optional specialty activation mask
#   (`active_col`), and diverse algorithm (`xgb`/`lgb`/`hgb`).
# ============================================================

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class CitizenSpec:
    name: str
    district: str
    features: tuple[str, ...]
    target: str
    algo: str = "xgb"                 # "xgb", "lgb", "hgb"
    active_col: Optional[str] = None  # train & score strictly on specialty mask when set


# ---- Shared Domain Micro-Feature Slices (strictly domain-scoped!) ----
_REG_CORE = (
    "reg_ema_8_21_diff", "reg_ema_21_50_diff", "reg_price_vs_ema50", "reg_price_vs_ema200",
    "reg_ema50_slope", "reg_ema200_slope", "reg_adx_14", "reg_ker_20", "reg_ker_60",
)
_REG_VOL = (
    "reg_bb_width", "reg_bb_pct", "reg_bb_squeeze", "reg_atr_ratio_7_14",
    "reg_atr_ratio_14_50", "reg_atr_pct_rank", "reg_atr_pct_price",
    "reg_range_20_atr", "reg_range_60_atr",
)
_PA_BODY = (
    "pa_body_atr", "pa_abs_body_atr", "pa_body_prev1_atr", "pa_body_prev2_atr",
    "pa_body_ratio", "pa_close_loc", "pa_range_atr", "pa_bull_3sum",
)
_PA_WICK = (
    "pa_upper_wick_atr", "pa_lower_wick_atr", "pa_upper_wick_ratio",
    "pa_lower_wick_ratio", "pa_close_loc", "pa_range_atr",
    "pa_dist_high_5", "pa_dist_low_5", "pa_dist_high_20", "pa_dist_low_20",
)
_SMC_SWING = (
    "smc_swing_trend", "smc_hh", "smc_hl", "smc_lh", "smc_ll",
    "smc_bull_bos_age", "smc_bear_bos_age", "smc_bull_choch_age", "smc_bear_choch_age",
    "smc_dist_swing_high", "smc_dist_swing_low", "smc_price_pos",
)
_SMC_INT = (
    "smc_internal_trend", "smc_trend_confluence", "smc_int_bull_bos_age", "smc_int_bear_bos_age",
    "smc_bull_fvg_size", "smc_bear_fvg_size", "smc_bull_fvg_active", "smc_bear_fvg_active",
    "smc_bull_fvg_dist", "smc_bear_fvg_dist", "smc_bull_fvg_age", "smc_bear_fvg_age",
)
_SMC_LIQ = (
    "smc_eqh", "smc_eql", "smc_eqh_sweep_age", "smc_eql_sweep_age",
    "smc_premium", "smc_equilibrium", "smc_discount", "smc_price_pos",
    "smc_dist_swing_high", "smc_dist_swing_low",
)


def _tf_cols(tf: str) -> tuple[str, ...]:
    p = tf.lower()
    return (
        f"mtf_{p}_rsi", f"mtf_{p}_ema20_dist", f"mtf_{p}_ema50_dist",
        f"mtf_{p}_ema200_dist", f"mtf_{p}_ema_slope", f"mtf_{p}_body_atr",
        f"mtf_{p}_ret1", f"mtf_{p}_atr_ratio", f"mtf_{p}_trend",
    )


_LVL_WALLS = (
    "sm_dist_sup_atr", "sm_dist_res_atr", "sm_n_sup_zones", "sm_n_res_zones",
    "sm_at_sup", "sm_at_res", "sm_near_sup_wall", "sm_near_res_wall",
    "sm_clean_air_buy", "sm_clean_air_sell", "sm_h1_ema20_dist",
)
_LVL_FLIPS = (
    "sm_bias_d1", "sm_bias_4h", "sm_trend_dir", "sm_dist_sup_flip_atr", "sm_dist_res_flip_atr",
    "sm_at_flip_sup", "sm_at_flip_res", "sm_at_mid_buy", "sm_at_mid_sell", "sm_mid_conf",
    "sm_dist_sup_atr", "sm_dist_res_atr",
)
_MOM_OSC = (
    "mom_rsi_14", "mom_rsi_7", "mom_rsi_delta3", "mom_macd", "mom_macd_sig",
    "mom_macd_hist", "mom_macd_hist_delta", "mom_roc_10",
)
_MOM_FLOW = (
    "mom_ret_3", "mom_ret_15", "mom_ret_60", "mom_vol_ratio", "mom_vol_mom",
    "mom_price_vs_vwap60", "mom_price_vs_vwap_day", "mom_pb_buy_ctx", "mom_pb_sell_ctx",
)
_SESS_BASE = (
    "sess_hour_sin", "sess_hour_cos", "sess_dow_ist",
    "reg_adx_14", "reg_atr_pct_rank", "mtf_h1_trend", "mtf_m15_trend",
    "sm_trend_dir", "smc_swing_trend", "mom_vol_ratio",
)
_RISK_BASE = (
    "risk_spread_pts", "risk_spread_atr", "risk_shock_up", "risk_shock_dn",
    "risk_range_spike", "risk_atr_below_min", "risk_vol_spike",
    "reg_atr_ratio_7_14", "reg_bb_width", "reg_ker_20",
    "sm_dist_sup_atr", "sm_dist_res_atr", "mtf_h1_m5_conflict",
)
_EXIT_BASE = (
    "reg_adx_14", "reg_ker_60", "reg_atr_ratio_14_50", "reg_price_vs_ema200",
    "sm_trend_dir", "sm_dist_sup_atr", "sm_dist_res_atr",
    "mtf_htf_bull_sum", "smc_trend_confluence", "mom_ret_15", "mom_vol_ratio",
    "risk_spread_atr",
)


CITIZEN_SPECS: tuple[CitizenSpec, ...] = (
    # ---- District 1: Regime & Volatility (10 Citizens) ----
    CitizenSpec("emp_reg_trend_bull", "regime", _REG_CORE + ("reg_atr_ratio_14_50", "reg_bb_pct"), "y_reg_trend_bull_60", "xgb"),
    CitizenSpec("emp_reg_trend_bear", "regime", _REG_CORE + ("reg_atr_ratio_14_50", "reg_bb_pct"), "y_reg_trend_bear_60", "lgb"),
    CitizenSpec("emp_reg_chop_trap", "regime", ("reg_adx_14", "reg_ker_20", "reg_ker_60", "reg_bb_width", "reg_range_20_atr", "reg_range_60_atr", "reg_atr_ratio_14_50"), "y_reg_chop_60", "hgb"),
    CitizenSpec("emp_reg_vol_expand", "regime", _REG_VOL + ("reg_adx_14",), "y_reg_vol_expand_30", "xgb"),
    CitizenSpec("emp_reg_vol_collapse", "regime", _REG_VOL + ("reg_ker_20",), "y_reg_vol_collapse_30", "lgb"),
    CitizenSpec("emp_reg_squeeze_break_up", "regime", _REG_VOL + ("reg_ema_8_21_diff", "pa_body_atr"), "y_reg_squeeze_up_30", "xgb", active_col="act_squeeze"),
    CitizenSpec("emp_reg_squeeze_break_dn", "regime", _REG_VOL + ("reg_ema_8_21_diff", "pa_body_atr"), "y_reg_squeeze_dn_30", "lgb", active_col="act_squeeze"),
    CitizenSpec("emp_reg_range_bound", "regime", ("reg_adx_14", "reg_ker_20", "reg_ker_60", "reg_bb_width", "reg_bb_pct", "reg_range_60_atr", "reg_dist_ema200_abs"), "y_reg_range_60", "hgb"),
    CitizenSpec("emp_reg_exhaustion_top", "regime", ("reg_price_vs_ema50", "reg_price_vs_ema200", "reg_dist_ema200_abs", "reg_bb_pct", "reg_atr_ratio_7_14", "mom_rsi_14", "pa_upper_wick_ratio"), "y_reg_exhaust_top_30", "xgb"),
    CitizenSpec("emp_reg_exhaustion_bot", "regime", ("reg_price_vs_ema50", "reg_price_vs_ema200", "reg_dist_ema200_abs", "reg_bb_pct", "reg_atr_ratio_7_14", "mom_rsi_14", "pa_lower_wick_ratio"), "y_reg_exhaust_bot_30", "lgb"),

    # ---- District 2: Price Action & Candle Geometry (10 Citizens) ----
    CitizenSpec("emp_pa_lower_wick_absorb", "price_action", _PA_WICK + ("pa_body_atr",), "y_pa_wick_buy_15", "xgb", active_col="act_lower_wick"),
    CitizenSpec("emp_pa_upper_wick_reject", "price_action", _PA_WICK + ("pa_body_atr",), "y_pa_wick_sell_15", "lgb", active_col="act_upper_wick"),
    CitizenSpec("emp_pa_bull_engulf", "price_action", _PA_BODY + ("pa_lower_wick_atr", "pa_dist_low_20"), "y_pa_bull_eng_15", "hgb", active_col="pa_bull_engulf"),
    CitizenSpec("emp_pa_bear_engulf", "price_action", _PA_BODY + ("pa_upper_wick_atr", "pa_dist_high_20"), "y_pa_bear_eng_15", "xgb", active_col="pa_bear_engulf"),
    CitizenSpec("emp_pa_bull_pinbar", "price_action", _PA_WICK + ("pa_body_ratio", "pa_bull_pinbar"), "y_pa_bull_pin_10", "lgb", active_col="pa_bull_pinbar"),
    CitizenSpec("emp_pa_bear_pinbar", "price_action", _PA_WICK + ("pa_body_ratio", "pa_bear_pinbar"), "y_pa_bear_pin_10", "xgb", active_col="pa_bear_pinbar"),
    CitizenSpec("emp_pa_body_expand_up", "price_action", _PA_BODY + ("pa_dist_high_5", "mom_vol_ratio"), "y_pa_expand_up_15", "lgb", active_col="act_body_up"),
    CitizenSpec("emp_pa_body_expand_dn", "price_action", _PA_BODY + ("pa_dist_low_5", "mom_vol_ratio"), "y_pa_expand_dn_15", "xgb", active_col="act_body_dn"),
    CitizenSpec("emp_pa_doji_indecision", "price_action", ("pa_body_ratio", "pa_range_atr", "pa_upper_wick_ratio", "pa_lower_wick_ratio", "pa_close_loc", "pa_dist_high_20", "pa_dist_low_20", "reg_bb_width"), "y_pa_indecision_15", "hgb", active_col="pa_doji"),
    CitizenSpec("emp_pa_3bar_reversal", "price_action", _PA_BODY + ("pa_3bar_rev_up", "pa_3bar_rev_dn", "pa_dist_high_5", "pa_dist_low_5"), "y_pa_3bar_rev_15", "xgb", active_col="pa_3bar_rev_any"),

    # ---- District 3: Smart Money Concepts (14 Citizens) ----
    CitizenSpec("emp_smc_bull_bos", "smc", _SMC_SWING, "y_smc_bull_bos_60", "xgb", active_col="act_bull_bos_recent"),
    CitizenSpec("emp_smc_bear_bos", "smc", _SMC_SWING, "y_smc_bear_bos_60", "lgb", active_col="act_bear_bos_recent"),
    CitizenSpec("emp_smc_bull_choch", "smc", _SMC_SWING + ("smc_trend_confluence",), "y_smc_bull_choch_90", "xgb", active_col="act_bull_choch_recent"),
    CitizenSpec("emp_smc_bear_choch", "smc", _SMC_SWING + ("smc_trend_confluence",), "y_smc_bear_choch_90", "lgb", active_col="act_bear_choch_recent"),
    CitizenSpec("emp_smc_int_bull_bos", "smc", _SMC_INT + ("smc_swing_trend",), "y_smc_int_bull_30", "hgb", active_col="act_int_bull_bos"),
    CitizenSpec("emp_smc_int_bear_bos", "smc", _SMC_INT + ("smc_swing_trend",), "y_smc_int_sell_30", "xgb", active_col="act_int_bear_bos"),
    CitizenSpec("emp_smc_bull_fvg", "smc", ("smc_bull_fvg_size", "smc_bull_fvg_active", "smc_bull_fvg_dist", "smc_bull_fvg_age", "smc_swing_trend", "smc_price_pos", "pa_lower_wick_ratio"), "y_smc_fvg_buy_30", "lgb", active_col="act_bull_fvg_ctx"),
    CitizenSpec("emp_smc_bear_fvg", "smc", ("smc_bear_fvg_size", "smc_bear_fvg_active", "smc_bear_fvg_dist", "smc_bear_fvg_age", "smc_swing_trend", "smc_price_pos", "pa_upper_wick_ratio"), "y_smc_fvg_sell_30", "xgb", active_col="act_bear_fvg_ctx"),
    CitizenSpec("emp_smc_eqh_sweep", "smc", _SMC_LIQ + ("pa_upper_wick_ratio",), "y_smc_eqh_fade_30", "lgb", active_col="act_eqh_sweep_ctx"),
    CitizenSpec("emp_smc_eql_sweep", "smc", _SMC_LIQ + ("pa_lower_wick_ratio",), "y_smc_eql_bounce_30", "xgb", active_col="act_eql_sweep_ctx"),
    CitizenSpec("emp_smc_discount_buy", "smc", _SMC_LIQ + ("smc_swing_trend", "smc_internal_trend"), "y_smc_disc_buy_60", "hgb", active_col="act_discount"),
    CitizenSpec("emp_smc_premium_sell", "smc", _SMC_LIQ + ("smc_swing_trend", "smc_internal_trend"), "y_smc_prem_sell_60", "lgb", active_col="act_premium"),
    CitizenSpec("emp_smc_conf_buy", "smc", ("smc_swing_trend", "smc_internal_trend", "smc_trend_confluence", "smc_price_pos", "smc_bull_bos_age", "smc_bull_fvg_dist", "smc_dist_swing_low", "smc_hh", "smc_hl"), "y_smc_conf_buy_90", "xgb"),
    CitizenSpec("emp_smc_conf_sell", "smc", ("smc_swing_trend", "smc_internal_trend", "smc_trend_confluence", "smc_price_pos", "smc_bear_bos_age", "smc_bear_fvg_dist", "smc_dist_swing_high", "smc_lh", "smc_ll"), "y_smc_conf_sell_90", "lgb"),

    # ---- District 4: Multi-Timeframe M5->D1 (12 Citizens) ----
    CitizenSpec("emp_mtf_m5_buy", "mtf", _tf_cols("M5") + ("reg_ema_8_21_diff",), "y_mtf_m5_buy_30", "xgb"),
    CitizenSpec("emp_mtf_m5_sell", "mtf", _tf_cols("M5") + ("reg_ema_8_21_diff",), "y_mtf_m5_sell_30", "lgb"),
    CitizenSpec("emp_mtf_m15_buy", "mtf", _tf_cols("M15") + ("mtf_m5_trend",), "y_mtf_m15_buy_60", "hgb"),
    CitizenSpec("emp_mtf_m15_sell", "mtf", _tf_cols("M15") + ("mtf_m5_trend",), "y_mtf_m15_sell_60", "xgb"),
    CitizenSpec("emp_mtf_m30_buy", "mtf", _tf_cols("M30") + ("mtf_m15_trend",), "y_mtf_m30_buy_90", "lgb"),
    CitizenSpec("emp_mtf_m30_sell", "mtf", _tf_cols("M30") + ("mtf_m15_trend",), "y_mtf_m30_sell_90", "xgb"),
    CitizenSpec("emp_mtf_h1_buy", "mtf", _tf_cols("H1") + ("mtf_m30_trend",), "y_mtf_h1_buy_120", "lgb"),
    CitizenSpec("emp_mtf_h1_sell", "mtf", _tf_cols("H1") + ("mtf_m30_trend",), "y_mtf_h1_sell_120", "hgb"),
    CitizenSpec("emp_mtf_h4_bias", "mtf", _tf_cols("H4") + ("mtf_h1_ema50_dist", "mtf_d1_trend"), "y_mtf_h4_bias_240", "xgb"),
    CitizenSpec("emp_mtf_d1_bias", "mtf", _tf_cols("D1") + ("mtf_h4_ema50_dist", "mtf_h4_trend"), "y_mtf_d1_bias_240", "lgb"),
    CitizenSpec("emp_mtf_m1_m5_sync", "mtf", ("reg_ema_8_21_diff", "mtf_m5_trend", "mtf_m5_ema20_dist", "mtf_m15_trend", "mtf_m30_trend", "mtf_m1_m5_sync", "mtf_htf_bull_sum"), "y_mtf_sync_exp_45", "hgb"),
    CitizenSpec("emp_mtf_counter_htf_trap", "mtf", ("mtf_h1_m5_conflict", "mtf_htf_bull_sum", "mtf_h1_ema50_dist", "mtf_h4_ema50_dist", "mtf_d1_trend", "mtf_m5_rsi", "mtf_m15_rsi"), "y_mtf_counter_fail_45", "xgb"),

    # ---- District 5: SM Levels & Walls (10 Citizens) ----
    CitizenSpec("emp_lvl_sup_bounce", "levels", _LVL_WALLS + ("pa_lower_wick_ratio", "sm_bias_d1"), "y_lvl_sup_bounce_60", "xgb", active_col="act_near_sup"),
    CitizenSpec("emp_lvl_res_reject", "levels", _LVL_WALLS + ("pa_upper_wick_ratio", "sm_bias_d1"), "y_lvl_res_reject_60", "lgb", active_col="act_near_res"),
    CitizenSpec("emp_lvl_sup_break", "levels", _LVL_WALLS + ("mom_ret_15", "mom_vol_ratio"), "y_lvl_sup_break_60", "hgb", active_col="act_near_sup"),
    CitizenSpec("emp_lvl_res_break", "levels", _LVL_WALLS + ("mom_ret_15", "mom_vol_ratio"), "y_lvl_res_break_60", "xgb", active_col="act_near_res"),
    CitizenSpec("emp_lvl_flip_buy", "levels", _LVL_FLIPS, "y_lvl_flip_buy_90", "lgb", active_col="act_flip_sup"),
    CitizenSpec("emp_lvl_flip_sell", "levels", _LVL_FLIPS, "y_lvl_flip_sell_90", "xgb", active_col="act_flip_res"),
    CitizenSpec("emp_lvl_mid_fib_buy", "levels", _LVL_FLIPS + ("pa_lower_wick_ratio",), "y_lvl_mid_buy_90", "hgb", active_col="act_mid_buy"),
    CitizenSpec("emp_lvl_mid_fib_sell", "levels", _LVL_FLIPS + ("pa_upper_wick_ratio",), "y_lvl_mid_sell_90", "lgb", active_col="act_mid_sell"),
    CitizenSpec("emp_lvl_clean_air_buy", "levels", _LVL_WALLS + ("sm_trend_dir", "sm_bias_4h"), "y_lvl_clean_buy_90", "xgb", active_col="sm_clean_air_buy"),
    CitizenSpec("emp_lvl_clean_air_sell", "levels", _LVL_WALLS + ("sm_trend_dir", "sm_bias_4h"), "y_lvl_clean_sell_90", "lgb", active_col="sm_clean_air_sell"),

    # ---- District 6: Momentum, Volume & Mean-Rev (10 Citizens) ----
    CitizenSpec("emp_mom_burst_buy", "momentum", _MOM_FLOW + ("mom_rsi_7",), "y_mom_burst_buy_15", "xgb", active_col="act_mom_burst_up"),
    CitizenSpec("emp_mom_burst_sell", "momentum", _MOM_FLOW + ("mom_rsi_7",), "y_mom_burst_sell_15", "lgb", active_col="act_mom_burst_dn"),
    CitizenSpec("emp_mom_ema_pullback_buy", "momentum", _MOM_OSC + ("mom_ret_15", "reg_price_vs_ema50", "mom_price_vs_vwap60"), "y_mom_pb_buy_30", "hgb", active_col="mom_pb_buy_ctx"),
    CitizenSpec("emp_mom_ema_pullback_sell", "momentum", _MOM_OSC + ("mom_ret_15", "reg_price_vs_ema50", "mom_price_vs_vwap60"), "y_mom_pb_sell_30", "xgb", active_col="mom_pb_sell_ctx"),
    CitizenSpec("emp_mom_vol_surge_buy", "momentum", ("mom_vol_ratio", "mom_vol_mom", "mom_ret_3", "mom_ret_15", "pa_body_atr", "mom_rsi_7"), "y_mom_vol_buy_30", "lgb", active_col="act_vol_surge"),
    CitizenSpec("emp_mom_vol_surge_sell", "momentum", ("mom_vol_ratio", "mom_vol_mom", "mom_ret_3", "mom_ret_15", "pa_body_atr", "mom_rsi_7"), "y_mom_vol_sell_30", "xgb", active_col="act_vol_surge"),
    CitizenSpec("emp_mom_macd_turn_buy", "momentum", _MOM_OSC + ("mom_ret_3",), "y_mom_macd_buy_30", "lgb"),
    CitizenSpec("emp_mom_macd_turn_sell", "momentum", _MOM_OSC + ("mom_ret_3",), "y_mom_macd_sell_30", "hgb"),
    CitizenSpec("emp_mom_vwap_snap_buy", "momentum", ("mom_price_vs_vwap60", "mom_price_vs_vwap_day", "mom_rsi_14", "mom_rsi_7", "mom_ret_15", "mom_vol_ratio"), "y_mom_vwap_buy_30", "xgb"),
    CitizenSpec("emp_mom_vwap_snap_sell", "momentum", ("mom_price_vs_vwap60", "mom_price_vs_vwap_day", "mom_rsi_14", "mom_rsi_7", "mom_ret_15", "mom_vol_ratio"), "y_mom_vwap_sell_30", "lgb"),

    # ---- District 7: Session & Micro-Clock (10 Citizens) ----
    CitizenSpec("emp_sess_london_open_buy", "session", _SESS_BASE + ("reg_bb_width",), "y_sess_ldn_open_buy", "xgb", active_col="sess_in_london_open"),
    CitizenSpec("emp_sess_london_open_sell", "session", _SESS_BASE + ("reg_bb_width",), "y_sess_ldn_open_sell", "lgb", active_col="sess_in_london_open"),
    CitizenSpec("emp_sess_london_core_buy", "session", _SESS_BASE + ("sm_dist_res_atr",), "y_sess_ldn_core_buy", "xgb", active_col="sess_in_london_core"),
    CitizenSpec("emp_sess_london_core_sell", "session", _SESS_BASE + ("sm_dist_sup_atr",), "y_sess_ldn_core_sell", "lgb", active_col="sess_in_london_core"),
    CitizenSpec("emp_sess_ny_power_buy", "session", _SESS_BASE + ("sm_dist_res_atr",), "y_sess_ny_pwr_buy", "hgb", active_col="sess_in_ny_power"),
    CitizenSpec("emp_sess_ny_power_sell", "session", _SESS_BASE + ("sm_dist_sup_atr",), "y_sess_ny_pwr_sell", "xgb", active_col="sess_in_ny_power"),
    CitizenSpec("emp_sess_ny_late_buy", "session", _SESS_BASE + ("reg_ker_20",), "y_sess_ny_late_buy", "lgb", active_col="sess_in_ny_late"),
    CitizenSpec("emp_sess_ny_late_sell", "session", _SESS_BASE + ("reg_ker_20",), "y_sess_ny_late_sell", "xgb", active_col="sess_in_ny_late"),
    CitizenSpec("emp_sess_scalp_15m", "session", _SESS_BASE + ("sess_in_peak_alpha", "reg_atr_ratio_7_14"), "y_sess_scalp_15", "hgb"),
    CitizenSpec("emp_sess_swing_90m", "session", _SESS_BASE + ("sess_in_peak_alpha", "reg_ker_60"), "y_sess_swing_90", "lgb"),

    # ---- District 8: Risk, Danger & Runner Exit (12 Citizens) ----
    CitizenSpec("emp_risk_fast5m_sl_buy", "risk_exit", _RISK_BASE + ("pa_upper_wick_ratio",), "y_risk_fast5m_sl_buy", "xgb"),
    CitizenSpec("emp_risk_fast5m_sl_sell", "risk_exit", _RISK_BASE + ("pa_lower_wick_ratio",), "y_risk_fast5m_sl_sell", "lgb"),
    CitizenSpec("emp_risk_early15m_sl_buy", "risk_exit", _RISK_BASE + ("mtf_m5_rsi", "sm_bias_4h"), "y_risk_early15m_sl_buy", "hgb"),
    CitizenSpec("emp_risk_early15m_sl_sell", "risk_exit", _RISK_BASE + ("mtf_m5_rsi", "sm_bias_4h"), "y_risk_early15m_sl_sell", "xgb"),
    CitizenSpec("emp_risk_mae_spike_buy", "risk_exit", _RISK_BASE + ("reg_price_vs_ema50", "pa_range_atr"), "y_risk_mae_spike_buy", "lgb"),
    CitizenSpec("emp_risk_mae_spike_sell", "risk_exit", _RISK_BASE + ("reg_price_vs_ema50", "pa_range_atr"), "y_risk_mae_spike_sell", "xgb"),
    CitizenSpec("emp_risk_spread_chop", "risk_exit", ("risk_spread_pts", "risk_spread_atr", "risk_atr_below_min", "reg_adx_14", "reg_ker_20", "reg_bb_width", "sess_hour_sin", "sess_hour_cos"), "y_risk_spread_chop", "hgb"),
    CitizenSpec("emp_exit_tp_prob_buy", "risk_exit", _EXIT_BASE + ("sm_clean_air_buy",), "y_exit_tp_buy_90", "xgb"),
    CitizenSpec("emp_exit_tp_prob_sell", "risk_exit", _EXIT_BASE + ("sm_clean_air_sell",), "y_exit_tp_sell_90", "lgb"),
    CitizenSpec("emp_exit_runner_buy", "risk_exit", _EXIT_BASE + ("reg_bb_width", "mtf_d1_trend"), "y_exit_runner_buy_180", "xgb"),
    CitizenSpec("emp_exit_runner_sell", "risk_exit", _EXIT_BASE + ("reg_bb_width", "mtf_d1_trend"), "y_exit_runner_sell_180", "lgb"),
    CitizenSpec("emp_exit_be_survival", "risk_exit", _EXIT_BASE + ("risk_range_spike", "reg_ker_20"), "y_exit_be_survival", "hgb"),
)

# ---- Tier 2: 8 District Heads (each sees ONLY its own district's OOF citizens + active flags) ----
HEAD_SPECS: dict[str, dict] = {
    "head_regime":       {"district": "regime",       "target": "y_head_regime_clean",  "algo": "logit"},
    "head_price_action": {"district": "price_action", "target": "y_dir_30_buy",         "algo": "logit"},
    "head_smc":          {"district": "smc",          "target": "y_dir_90_buy",         "algo": "lgb"},
    "head_mtf":          {"district": "mtf",          "target": "y_dir_120_buy",        "algo": "logit"},
    "head_levels":       {"district": "levels",       "target": "y_dir_90_buy",         "algo": "lgb"},
    "head_momentum":     {"district": "momentum",     "target": "y_dir_30_buy",         "algo": "logit"},
    "head_session":      {"district": "session",      "target": "y_dir_60_buy",         "algo": "lgb"},
    "head_risk_exit":    {"district": "risk_exit",    "target": "y_head_survival_safe", "algo": "logit"},
}

# ---- Tier 3: 3 Senior Executive Directors (truly distinct inputs & distinct targets!) ----
DIRECTOR_SPECS: dict[str, dict] = {
    "dir_alpha": {
        "heads": ("head_regime", "head_price_action", "head_smc", "head_mtf", "head_levels", "head_momentum", "head_session"),
        "target": "y_exec_alpha_dir",
        "algo": "logit",
    },
    "dir_defense": {
        "heads": ("head_regime", "head_levels", "head_risk_exit", "head_session", "head_mtf"),
        "target": "y_exec_defense_surv",
        "algo": "logit",
    },
    "dir_portfolio": {
        "heads": ("head_regime", "head_session", "head_risk_exit", "head_smc", "head_mtf"),
        "target": "y_exec_portfolio_runner",
        "algo": "logit",
    },
}

# ---- Tier 4: 1 Supreme CEO Boss Meta-Judge ----
BOSS_SPEC = {
    "name": "boss_ceo",
    "algo": "logit",  # L2-regularized Walk-Forward Meta-Judge (calibrated, low variance!)
}

# Strict invariants — guaranteed EXACTLY 100 unique registered AI models!
_CITIZEN_NAMES = [c.name for c in CITIZEN_SPECS]
assert len(CITIZEN_SPECS) == 88, f"Expected 88 citizens, got {len(CITIZEN_SPECS)}"
assert len(set(_CITIZEN_NAMES)) == 88, "Duplicate citizen names detected!"
assert len(HEAD_SPECS) == 8, f"Expected 8 heads, got {len(HEAD_SPECS)}"
assert len(DIRECTOR_SPECS) == 3, f"Expected 3 directors, got {len(DIRECTOR_SPECS)}"
TOTAL_MODELS = len(CITIZEN_SPECS) + len(HEAD_SPECS) + len(DIRECTOR_SPECS) + 1
assert TOTAL_MODELS == 100, f"Expected 100 total models, got {TOTAL_MODELS}"

CITIZEN_BY_NAME = {c.name: c for c in CITIZEN_SPECS}
DISTRICT_CITIZENS = {
    d: [c.name for c in CITIZEN_SPECS if c.district == d]
    for d in ("regime", "price_action", "smc", "mtf", "levels", "momentum", "session", "risk_exit")
}
