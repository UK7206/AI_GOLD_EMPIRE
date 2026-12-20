# ============================================================
#   AI Gold Empire - Untouched Out-of-Sample Backtest Engine
#   Simulates EXACT live rules over May 6 -> Dec 17, 2026:
#     - Real historical Exness spread deducted on entry/exit
#     - ATR*3.5 SL / ATR*7.0 TP (hard cap $15 / 0.01 lot)
#     - MIN_ATR = 1.7 pts, MAX_SPREAD = 0.70 pts
#     - Exact IST peak alpha session filter
#     - SM Levels v6 AUTO (SHIELD -> SNIPER @ 25% DD)
#     - 88% -> 80% + 13% Infinite Runner Mode
#     - 40-min BE / loss cooldown
#     - 4H timeout for non-runner trades
#     - Conservative bar-by-bar SL-first execution
#   Produces `AI_GOLD_EMPIRE_backtest_trades.csv` and compares
#   head-to-head vs `GOLD_BOT_HYBRID_backtest_trades.csv`!
# ============================================================

import argparse
import logging
import os
import time

import numpy as np
import pandas as pd

import config
from data_collector import load_native_mtf_data
from empire_features import compute_empire_features
from empire_inference import load_empire_runtime, predict_empire_batch

logger = logging.getLogger(__name__)


def simulate_trades(
    df_feat: pd.DataFrame,
    preds: pd.DataFrame,
    boss_min: float | None = None,
    edge_min: float | None = None,
    def_min: float | None = None,
    use_sm_guard: bool = True,
    starting_balance: float = 100.0,
) -> tuple[pd.DataFrame, dict]:
    b_min = float(config.BOSS_CONF_MIN if boss_min is None else boss_min)
    e_min = float(config.ALPHA_EDGE_MIN if edge_min is None else edge_min)
    d_min = float(config.DEFENSE_SURVIVAL_MIN if def_min is None else def_min)

    highs = df_feat["high_raw"].to_numpy(dtype=np.float64)
    lows = df_feat["low_raw"].to_numpy(dtype=np.float64)
    closes = df_feat["close_raw"].to_numpy(dtype=np.float64)
    atrs = df_feat["atr_14_raw"].to_numpy(dtype=np.float64)
    spreads = df_feat["spread_price"].to_numpy(dtype=np.float64)
    in_peak = df_feat["sess_in_peak_alpha"].to_numpy(dtype=np.float32) > 0.5
    sm_trend = df_feat["sm_trend_dir"].to_numpy(dtype=np.float32)
    sm_bd1 = df_feat["sm_bias_d1"].to_numpy(dtype=np.float32)
    sm_b4h = df_feat["sm_bias_4h"].to_numpy(dtype=np.float32)
    sm_dsup = df_feat["sm_dist_sup_atr"].to_numpy(dtype=np.float32)
    sm_dres = df_feat["sm_dist_res_atr"].to_numpy(dtype=np.float32)
    sm_at_sup = (df_feat["sm_at_sup"].to_numpy(dtype=np.float32) > 0.5) | (df_feat["sm_at_mid_buy"].to_numpy(dtype=np.float32) > 0.5)
    sm_at_res = (df_feat["sm_at_res"].to_numpy(dtype=np.float32) > 0.5) | (df_feat["sm_at_mid_sell"].to_numpy(dtype=np.float32) > 0.5)
    h1_trend = df_feat["mtf_h1_ema200_dist"].to_numpy(dtype=np.float32)

    boss_p = preds["boss_prob"].to_numpy(dtype=np.float32)
    alpha_p = preds["dir_alpha"].to_numpy(dtype=np.float32)
    alpha_e = preds["alpha_edge"].to_numpy(dtype=np.float32)
    def_p = preds["dir_defense"].to_numpy(dtype=np.float32)
    port_p = preds["dir_portfolio"].to_numpy(dtype=np.float32)
    sides = preds["side"].to_numpy(dtype=np.float32)
    head_agree = preds["head_agree_ratio"].to_numpy(dtype=np.float32)
    regime_chop = preds["regime_chop"].to_numpy(dtype=bool) if "regime_chop" in preds else np.zeros(len(preds), dtype=bool)

    # Timestamps in IST for exact trade log parity
    times_ist = df_feat.index + pd.Timedelta(seconds=19800)
    epochs = (df_feat.index.as_unit("s").asi8 if hasattr(df_feat.index, "as_unit") else (df_feat.index.asi8 // 10**9)).astype(np.int64)

    sl_mult = float(config.ATR_SL_MULT)
    tp_mult = float(config.ATR_TP_MULT)
    max_sl = float(config.MAX_SL_POINTS)
    min_atr = float(config.MIN_ATR_POINTS)
    max_spread = float(config.MAX_SPREAD_POINTS)
    max_daily_loss = float(config.MAX_DAILY_LOSS)
    cd_sec = int(config.POST_SL_COOLDOWN_MINUTES) * 60
    max_hold_sec = int(config.MAX_HOLD_SECONDS)
    wall_min = float(config.HYBRID_WALL_MIN_ATR)
    dd_switch = float(config.HYBRID_DD_SWITCH_PCT)

    r_trig = float(config.RUNNER_TRIGGER_PCT)
    r_floor = float(config.RUNNER_SL_FLOOR_PCT)
    r_gap = float(config.RUNNER_TRAIL_GAP_PCT)

    balance = float(starting_balance)
    peak_bal = balance
    daily_pnl: dict[int, float] = {}
    last_sl_epoch = -10**12

    trades = []
    n = len(df_feat)
    i = 0

    while i < n - 2:
        ep = int(epochs[i])
        ist_day = int((ep + 19800) // 86400)

        # Hard Constitution Checks
        if daily_pnl.get(ist_day, 0.0) <= -max_daily_loss:
            i += 1
            continue
        if ep - last_sl_epoch < cd_sec:
            i += 1
            continue
        if not in_peak[i]:
            i += 1
            continue
        atr = float(atrs[i])
        sp = float(spreads[i])
        if atr < min_atr or sp > max_spread:
            i += 1
            continue
        sl_dist = atr * sl_mult
        if sl_dist > max_sl:
            i += 1
            continue

        # Tier 4 Executive Decision Gate
        if (
            boss_p[i] < b_min
            or alpha_e[i] < e_min
            or def_p[i] < d_min
            or head_agree[i] < float(getattr(config, "MIN_HEAD_AGREEMENT", 0.667))
            or regime_chop[i]
        ):
            i += 1
            continue

        is_buy = sides[i] > 0
        direction = "BUY" if is_buy else "SELL"
        dir_int = 1 if is_buy else -1

        # HTF H1 EMA200 guard (skip counter-trend unless very strong near neutral)
        if getattr(config, "HTF_FILTER_ENABLED", True):
            if is_buy and h1_trend[i] < -0.5:
                i += 1
                continue
            if (not is_buy) and h1_trend[i] > 0.5:
                i += 1
                continue

        # SM Levels v6 AUTO guard (SHIELD -> SNIPER @ 25% DD)
        dd_pct = ((peak_bal - balance) / peak_bal * 100.0) if peak_bal > 0 else 0.0
        active_mode = "SNIPER" if dd_pct >= dd_switch else "SHIELD"
        wall_gap = float(sm_dres[i] if is_buy else sm_dsup[i])
        at_zone = bool(sm_at_sup[i] if is_buy else sm_at_res[i])
        if use_sm_guard:
            if int(round(sm_trend[i])) != dir_int:
                i += 1
                continue
            if active_mode == "SNIPER":
                if not at_zone:
                    i += 1
                    continue
            else:
                if wall_gap < wall_min:
                    i += 1
                    continue

        # Entry & SL/TP (realistic spread!)
        lot = 0.01  # apples-to-apples vs baseline ($100 account, 0.01 lot)
        entry = (closes[i] + sp) if is_buy else closes[i]
        tp_dist = atr * tp_mult
        sl_px = (entry - sl_dist) if is_buy else (entry + sl_dist)
        tp_px = (entry + tp_dist) if is_buy else (entry - tp_dist)
        orig_sl = sl_px
        orig_tp = tp_px
        spread_buf = 0.35

        # Simulate trade bar-by-bar conservatively (SL checked BEFORE TP!)
        runner_active = False
        be_active = False
        peak_fav = entry
        exit_j = i + 1
        exit_px = entry
        exit_reason = "EOD"

        for j in range(i + 1, n):
            hi = highs[j]
            lo = lows[j]
            cur_sp = spreads[j]
            ej = int(epochs[j])

            if is_buy:
                # 1. Check SL FIRST (conservative)
                if lo <= sl_px:
                    exit_j = j
                    exit_px = sl_px
                    exit_reason = "RUNNER_SL" if runner_active else ("BE_OR_TRAIL_SL" if be_active else "SL")
                    break
                # 2. Check TP if runner not active
                if (not runner_active) and hi >= tp_px:
                    exit_j = j
                    exit_px = tp_px
                    exit_reason = "TP"
                    break
                # 3. Runner / BE updates for subsequent bars
                if hi > peak_fav:
                    peak_fav = hi
                if (not runner_active) and hi >= entry + r_trig * tp_dist:
                    runner_active = True
                    sl_px = max(sl_px, entry + r_floor * tp_dist)
                if runner_active:
                    sl_px = max(sl_px, peak_fav - r_gap * tp_dist)
                elif (not be_active) and hi >= entry + 0.80 * tp_dist:
                    be_active = True
                    sl_px = max(sl_px, entry + spread_buf)
            else:
                # SELL closes at ask = price + spread
                hi_ask = hi + cur_sp
                lo_ask = lo + cur_sp
                if hi_ask >= sl_px:
                    exit_j = j
                    exit_px = sl_px
                    exit_reason = "RUNNER_SL" if runner_active else ("BE_OR_TRAIL_SL" if be_active else "SL")
                    break
                if (not runner_active) and lo_ask <= tp_px:
                    exit_j = j
                    exit_px = tp_px
                    exit_reason = "TP"
                    break
                if lo_ask < peak_fav:
                    peak_fav = lo_ask
                if (not runner_active) and lo_ask <= entry - r_trig * tp_dist:
                    runner_active = True
                    sl_px = min(sl_px, entry - r_floor * tp_dist)
                if runner_active:
                    sl_px = min(sl_px, peak_fav + r_gap * tp_dist)
                elif (not be_active) and lo_ask <= entry - 0.80 * tp_dist:
                    be_active = True
                    sl_px = min(sl_px, entry - spread_buf)

            # 4H timeout for non-runner positions
            if (not runner_active) and (ej - ep >= max_hold_sec):
                exit_j = j
                exit_px = closes[j] if is_buy else (closes[j] + cur_sp)
                exit_reason = "TIME_4H"
                break
            exit_j = j
            exit_px = closes[j] if is_buy else (closes[j] + cur_sp)

        pnl_pts = (exit_px - entry) if is_buy else (entry - exit_px)
        pnl_usd = round(pnl_pts * (lot * 100.0), 2)
        r_mult = round(pnl_pts / sl_dist, 2) if sl_dist > 0 else 0.0

        balance = round(balance + pnl_usd, 2)
        if balance > peak_bal:
            peak_bal = balance
        new_dd = round((peak_bal - balance) / peak_bal * 100.0, 2) if peak_bal > 0 else 0.0

        exit_day = int((int(epochs[exit_j]) + 19800) // 86400)
        daily_pnl[exit_day] = daily_pnl.get(exit_day, 0.0) + pnl_usd
        if pnl_usd < 1.0 and exit_reason in ("SL", "BE_OR_TRAIL_SL"):
            last_sl_epoch = int(epochs[exit_j])

        t_in = times_ist[i]
        t_out = times_ist[exit_j]
        trades.append({
            "Trade_No": len(trades) + 1,
            "Active_Mode": active_mode if active_mode == "SHIELD" else "SNIPER (DD>=25% Guard)",
            "Direction": direction,
            "Lot": lot,
            "Entry_Date": t_in.strftime("%d-%b-%Y"),
            "Entry_Time_IST": t_in.strftime("%H:%M"),
            "Exit_Date": t_out.strftime("%d-%b-%Y"),
            "Exit_Time_IST": t_out.strftime("%H:%M"),
            "Hold_Mins": int(round((int(epochs[exit_j]) - ep) / 60.0)),
            "Entry_Price": round(entry, 3),
            "Exit_Price": round(exit_px, 3),
            "Initial_SL": round(orig_sl, 3),
            "Initial_TP": round(orig_tp, 3),
            "SL_Dist_Pts": round(sl_dist, 2),
            "Spread_Pts": round(sp, 2),
            "Boss_Conf_Pct": round(float(boss_p[i]) * 100.0, 2),
            "Alpha_Dir_Pct": round(float(alpha_p[i]) * 100.0, 2),
            "Defense_Surv_Pct": round(float(def_p[i]) * 100.0, 2),
            "Portfolio_Run_Pct": round(float(port_p[i]) * 100.0, 2),
            "SM_Trend_D1_4H": f"D1:{int(sm_bd1[i]):+d}/4H:{int(sm_b4h[i]):+d}",
            "SM_Wall_Gap_ATR": round(wall_gap, 2),
            "SM_At_Zone": at_zone,
            "Exit_Reason": exit_reason,
            "Runner_Activated": runner_active,
            "Net_PnL_USD": pnl_usd,
            "R_Multiple": r_mult,
            "Balance_USD": balance,
            "Peak_Balance_USD": round(peak_bal, 2),
            "DD_From_Peak_Pct": new_dd,
        })
        i = exit_j + 1

    tdf = pd.DataFrame(trades)
    if tdf.empty:
        summary = {"trades": 0, "wins": 0, "losses": 0, "wr": 0.0, "pf": 0.0, "net_pnl": 0.0, "final_bal": starting_balance, "max_dd": 0.0}
    else:
        wins = int((tdf["Net_PnL_USD"] > 0).sum())
        losses = int((tdf["Net_PnL_USD"] <= 0).sum())
        gp = float(tdf.loc[tdf["Net_PnL_USD"] > 0, "Net_PnL_USD"].sum())
        gl = float(-tdf.loc[tdf["Net_PnL_USD"] < 0, "Net_PnL_USD"].sum())
        summary = {
            "trades": len(tdf),
            "wins": wins,
            "losses": losses,
            "wr": round(wins / len(tdf) * 100.0, 2),
            "pf": round(gp / gl, 2) if gl > 0 else float("inf"),
            "net_pnl": round(float(tdf["Net_PnL_USD"].sum()), 2),
            "final_bal": round(float(tdf["Balance_USD"].iloc[-1]), 2),
            "max_dd": round(float(tdf["DD_From_Peak_Pct"].max()), 2),
            "exit_reasons": tdf["Exit_Reason"].value_counts().to_dict(),
        }
    return tdf, summary


def run_oos_benchmark(
    boss_min: float | None = None,
    edge_min: float | None = None,
    def_min: float | None = None,
    save_csv: bool = True,
) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    logger.info("=" * 68)
    logger.info(f"UNTOUCHED OOS BACKTEST | {config.OOS_START_DATE} -> {config.OOS_END_DATE}")
    logger.info("=" * 68)

    # Load M1 with 2-week warmup before OOS_START_DATE so rolling features are exact
    frames = load_native_mtf_data(start_date="2026-04-20", end_date=config.OOS_END_DATE)
    df_feat = compute_empire_features(frames, trim_start=config.OOS_START_DATE, trim_end=config.OOS_END_DATE)
    rt = load_empire_runtime()
    logger.info(f"Loaded bundle trained through: {rt['trained_through']} (Active citizens: {rt['active_citizens']}/88)")
    preds = predict_empire_batch(df_feat, rt=rt)

    # Print diagnostic distribution of Boss/Alpha/Defense probabilities on OOS
    logger.info(
        f"OOS boss_prob quantiles [10,50,75,90,95,99%]: "
        f"{[round(float(x), 4) for x in np.quantile(preds['boss_prob'], [0.1,0.5,0.75,0.9,0.95,0.99])]}"
    )
    logger.info(
        f"OOS alpha_edge quantiles [50,75,90,95%]: "
        f"{[round(float(x), 4) for x in np.quantile(preds['alpha_edge'], [0.5,0.75,0.9,0.95])]}"
    )
    logger.info(
        f"OOS defense quantiles [10,25,50,75,90%]: "
        f"{[round(float(x), 4) for x in np.quantile(preds['dir_defense'], [0.1,0.25,0.5,0.75,0.9])]}"
    )

    tdf, summary = simulate_trades(df_feat, preds, boss_min=boss_min, edge_min=edge_min, def_min=def_min)
    logger.info(f"AI GOLD EMPIRE OOS ({time.time() - t0:.1f}s): {summary}")

    if save_csv:
        out_path = os.path.join(config.BASE_DIR, "AI_GOLD_EMPIRE_backtest_trades.csv")
        tdf.to_csv(out_path, index=False)
        logger.info(f"Saved trade ledger: {out_path}")

    # Side-by-side comparison vs baseline CSV
    base_csv = os.path.join(os.path.dirname(config.BASE_DIR), "GOLD_BOT_HYBRID_backtest_trades.csv")
    if os.path.exists(base_csv):
        bt = pd.read_csv(base_csv)
        bw = int((bt["Net_PnL_USD"] > 0).sum())
        gp = float(bt.loc[bt["Net_PnL_USD"] > 0, "Net_PnL_USD"].sum())
        gl = float(-bt.loc[bt["Net_PnL_USD"] < 0, "Net_PnL_USD"].sum())
        print("\n=== HEAD-TO-HEAD OOS COMPARISON (May 6 - Dec 17, 2026) ===")
        print(f"Metric        | GOLD BOT HYBRID | AI GOLD EMPIRE")
        print(f"--------------+-----------------+----------------")
        print(f"Trades        | {len(bt):>15d} | {summary['trades']:>14d}")
        print(f"Win Rate      | {bw/len(bt)*100:>14.2f}% | {summary['wr']:>13.2f}%")
        print(f"Profit Factor | {gp/gl:>15.2f} | {summary['pf']:>14.2f}")
        print(f"Final Balance | ${bt['Balance_USD'].iloc[-1]:>14.2f} | ${summary['final_bal']:>13.2f}")
        print(f"Max Drawdown  | {bt['DD_From_Peak_Pct'].max():>14.2f}% | {summary['max_dd']:>13.2f}%")
        print(f"==========================================================\n")
    return tdf, summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--boss-min", type=float, default=None)
    p.add_argument("--edge-min", type=float, default=None)
    p.add_argument("--def-min", type=float, default=None)
    args = p.parse_args()
    run_oos_benchmark(boss_min=args.boss_min, edge_min=args.edge_min, def_min=args.def_min)
