# ============================================================
#   AI Gold Empire ("Mega City") - Live Main Bot Loop
#   Runs full 100-model hierarchy (<150 ms) on every closed M1
#   candle with Board Constitution safety rails.
# ============================================================

import argparse
import io
import logging
import os
import sys
import time
from datetime import datetime, timezone

import MetaTrader5 as mt5
import pytz

BOT_DIR = os.path.dirname(os.path.abspath(__file__))
if BOT_DIR not in sys.path:
    sys.path.insert(0, BOT_DIR)

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import config
from data_collector import (
    check_demand_supply,
    connect_mt5,
    fetch_live_mtf_bundle,
    fetch_ohlcv,
    get_account_info,
    get_current_price,
    get_open_positions,
)
from empire_inference import load_empire_runtime, predict_empire_live
from news_filter import is_news_blackout
from position_manager import manage_time_based_exits, manage_trailing_stops
from risk_manager import (
    calculate_lot_size,
    calculate_sl_tp,
    check_daily_loss_limit,
    check_session_allowed,
    validate_trade,
)
from sm_levels_hybrid import evaluate_sm_hybrid_from_row, get_active_hybrid_mode
from telegram_alert import send_telegram_message
import trade_executor as _te
from trade_executor import (
    check_closed_positions,
    close_all_positions,
    has_open_position,
    log_trade,
    open_trade,
)

logger = logging.getLogger(__name__)
_LOCK_HANDLE = None


def _acquire_lock() -> bool:
    global _LOCK_HANDLE
    lock_path = os.path.join(config.LOGS_DIR, "empire_bot.lock")
    try:
        _LOCK_HANDLE = open(lock_path, "a+")
        if os.name == "nt":
            import msvcrt
            _LOCK_HANDLE.seek(0)
            msvcrt.locking(_LOCK_HANDLE.fileno(), msvcrt.LK_NBLCK, 1)
        return True
    except Exception:
        return False


def _is_friday_close(now_utc: datetime) -> bool:
    ny_now = now_utc.astimezone(pytz.timezone("America/New_York"))
    return ny_now.weekday() == 4 and (ny_now.hour > 16 or (ny_now.hour == 16 and ny_now.minute >= 30))


def run_cycle(rt: dict, dry_run: bool = False) -> None:
    now_utc = datetime.now(timezone.utc)
    ny_now = now_utc.astimezone(pytz.timezone("America/New_York"))
    if _is_friday_close(now_utc):
        logger.warning("Friday close guard active — closing open Empire positions.")
        if not dry_run:
            close_all_positions()
        return
    if ny_now.weekday() == 5 or (ny_now.weekday() == 6 and ny_now.hour < 18):
        logger.info("Market closed (weekend).")
        return

    if not dry_run:
        check_closed_positions()
        manage_trailing_stops()
        manage_time_based_exits()

    acc = get_account_info()
    if not acc:
        logger.warning("MT5 disconnected — attempting reconnect...")
        if not connect_mt5(use_current_terminal=(config.MT5_LOGIN == 0)):
            return
        acc = get_account_info()
    bal = acc["balance"] if acc else 0.0

    if not dry_run and has_open_position():
        logger.info("Empire position open — managing trailing stop.")
        return

    if bal > 0:
        get_active_hybrid_mode(bal)

    ok_sess, sess_msg = check_session_allowed()
    if not ok_sess and not dry_run:
        logger.info(sess_msg)
        return
    ok_daily, daily_msg = check_daily_loss_limit()
    if not ok_daily and not dry_run:
        logger.warning(daily_msg)
        return
    if getattr(config, "NEWS_FILTER_ENABLED", True) and not dry_run:
        nb = is_news_blackout()
        if nb:
            logger.info(f"NEWS BLACKOUT: {nb.get('event')} @ {nb.get('news_time_ist')} IST")
            return

    df_m1 = fetch_ohlcv(config.SYMBOL, "M1", bars=config.EMPIRE_LOOKBACK_M1, exclude_forming=True)
    if df_m1.empty:
        return
    m1_last_ep = int(df_m1.index[-1].timestamp())
    htf = fetch_live_mtf_bundle(m1_last_epoch=m1_last_ep)
    if not htf:
        return
    frames = {"M1": df_m1, **htf}

    boss_res, df_feat = predict_empire_live(frames, rt=rt)
    logger.info(
        f"EMPIRE CEO | Decision={boss_res['decision']} (cand={boss_res['candidate_dir']}) | "
        f"Boss={boss_res['confidence']:.3f} | Alpha={boss_res['alpha_dir']:.3f} | "
        f"Defense={boss_res['defense_survival']:.3f} | Runner={boss_res['portfolio_runner']:.3f} | "
        f"Active={boss_res['active_citizens']}/88 | Latency={boss_res['latency_ms']:.1f}ms"
    )
    if boss_res["decision"] == "HOLD":
        return

    direction = boss_res["decision"]
    cur_atr = float(df_feat["atr_14_raw"].iloc[-1])
    if cur_atr < float(config.MIN_ATR_POINTS):
        logger.info(f"CHOPPY ATR BLOCKED: {cur_atr:.2f} < {config.MIN_ATR_POINTS}")
        return

    last_sl_ts = float(getattr(_te, "LAST_SL_TIME", 0.0))
    if last_sl_ts > 0 and (time.time() - last_sl_ts) / 60.0 < config.POST_SL_COOLDOWN_MINUTES:
        logger.info("POST-SL COOLDOWN active.")
        return

    sm_ok, sm_info, sm_reason = evaluate_sm_hybrid_from_row(direction, df_feat.iloc[-1], bal)
    logger.info(sm_reason)
    if not sm_ok:
        return

    if dry_run:
        logger.info(f"[DRY RUN] Would evaluate {direction} trade | {sm_reason}")
        return

    flow = check_demand_supply(config.SYMBOL)
    if (direction == "BUY" and flow == "HIGH_SUPPLY") or (direction == "SELL" and flow == "HIGH_DEMAND"):
        logger.warning(f"Orderflow veto: {direction} vs {flow}")
        return

    lot = calculate_lot_size(cur_atr)
    if boss_res["confidence"] < config.PORTFOLIO_HIGH_CONV or boss_res["portfolio_runner"] < 0.50:
        lot = config.MIN_LOT

    tick = get_current_price(config.SYMBOL)
    entry = (tick["ask"] if direction == "BUY" else tick["bid"]) if tick else float(df_feat["close_raw"].iloc[-1])
    sl_tp = calculate_sl_tp(entry, direction, cur_atr)
    if not validate_trade(direction, lot, sl_tp["sl"], sl_tp["tp"], entry):
        return

    res = open_trade(direction, lot, sl_tp["sl"], sl_tp["tp"], reason=f"CEO:{boss_res['confidence']:.2f}")
    if res["success"]:
        log_trade(direction, lot, res["price"], sl_tp["sl"], sl_tp["tp"], res["ticket"], boss_res, sm_reason)


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Gold Empire Live Bot")
    parser.add_argument("--dry-check", action="store_true", help="Load 100-model bundle & exit cleanly (boot check)")
    parser.add_argument("--once", action="store_true", help="Run a single live dry-run cycle on MT5")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(config.LOG_FILE, encoding="utf-8")],
    )

    rt = load_empire_runtime()
    logger.info(f"Loaded AI Gold Empire bundle | Models={rt['total_models']} | Active Citizens={rt['active_citizens']}/88 | TrainedThrough={rt['trained_through']}")
    if args.dry_check:
        print("DRY_CHECK_OK")
        return

    if not _acquire_lock():
        logger.critical("Another AI Gold Empire instance is already running.")
        sys.exit(1)

    if not connect_mt5(use_current_terminal=(config.MT5_LOGIN == 0)):
        sys.exit(1)

    if args.once:
        run_cycle(rt, dry_run=True)
        return

    send_telegram_message(f"<b>AI GOLD EMPIRE Started</b>\nSymbol: {config.SYMBOL} | Magic: {config.MAGIC_NUMBER}\nModels: 100 ({rt['active_citizens']}/88 active citizens)")
    while True:
        try:
            run_cycle(rt, dry_run=False)
        except Exception as e:
            logger.error(f"Cycle error: {e}", exc_info=True)
        now = time.time()
        next_m1 = ((int(now) // 60) + 1) * 60 + 3
        while time.time() < next_m1:
            rem = next_m1 - time.time()
            pos = [p for p in get_open_positions(config.SYMBOL) if p.magic == config.MAGIC_NUMBER]
            if pos:
                check_closed_positions()
                manage_trailing_stops()
                time.sleep(min(5.0, max(0.5, rem)))
            else:
                time.sleep(min(10.0, max(0.5, rem)))


if __name__ == "__main__":
    main()
