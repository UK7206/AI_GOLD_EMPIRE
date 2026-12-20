# ============================================================
#   AI Gold Empire - Trade Executor (MAGIC = 20261217)
# ============================================================

import csv
import json
import logging
import os
import time
from datetime import datetime

import MetaTrader5 as mt5

import config
from data_collector import get_account_info, get_open_positions
from telegram_alert import send_telegram_message

logger = logging.getLogger(__name__)

TRACKED_POSITIONS = None
POST_SL_COOLDOWN_MINUTES = int(getattr(config, "POST_SL_COOLDOWN_MINUTES", 40))
COOLDOWN_PROFIT_EXEMPT = 1.0
LAST_SL_TIME = 0.0
CONSECUTIVE_SL_COUNT = 0
_COOLDOWN_STATE_PATH = os.path.join(config.LOGS_DIR, "cooldown_state.json")


def _load_cooldown_state() -> None:
    global LAST_SL_TIME, CONSECUTIVE_SL_COUNT
    try:
        if os.path.exists(_COOLDOWN_STATE_PATH):
            with open(_COOLDOWN_STATE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            LAST_SL_TIME = float(data.get("last_sl_time", 0.0))
            CONSECUTIVE_SL_COUNT = int(data.get("consecutive_sl_count", 0))
    except Exception:
        pass


def _save_cooldown_state() -> None:
    try:
        with open(_COOLDOWN_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump({"last_sl_time": LAST_SL_TIME, "consecutive_sl_count": CONSECUTIVE_SL_COUNT}, f)
    except Exception:
        pass


_load_cooldown_state()


def _get_filling_mode(symbol: str) -> int:
    sym_info = mt5.symbol_info(symbol)
    if sym_info is not None:
        fm = getattr(sym_info, "filling_mode", 0)
        if fm & 2:
            return mt5.ORDER_FILLING_IOC
        if fm & 1:
            return mt5.ORDER_FILLING_FOK
        return mt5.ORDER_FILLING_RETURN
    return mt5.ORDER_FILLING_IOC


def check_closed_positions() -> None:
    global TRACKED_POSITIONS, LAST_SL_TIME, CONSECUTIVE_SL_COUNT
    current = {p.ticket for p in get_open_positions(config.SYMBOL) if p.magic == config.MAGIC_NUMBER}
    if TRACKED_POSITIONS is None:
        TRACKED_POSITIONS = current
        return
    for ticket in TRACKED_POSITIONS - current:
        deals = mt5.history_deals_get(position=ticket)
        net_pl = 0.0
        has_sl = False
        has_tp = False
        if deals:
            for d in deals:
                net_pl += d.profit + d.commission + d.swap + d.fee
                if d.entry == 1:
                    has_sl |= d.reason == mt5.DEAL_REASON_SL
                    has_tp |= d.reason == mt5.DEAL_REASON_TP
        if net_pl >= COOLDOWN_PROFIT_EXEMPT:
            reason = "TP HIT" if has_tp else ("RUNNER PROFIT LOCK" if has_sl else "PROFIT CLOSED")
            LAST_SL_TIME = 0.0
            CONSECUTIVE_SL_COUNT = 0
        elif has_sl or net_pl < 0:
            reason = "BREAKEVEN SL" if (has_sl and net_pl >= 0) else "STOP LOSS HIT"
            LAST_SL_TIME = time.time()
            CONSECUTIVE_SL_COUNT += 1
        else:
            reason = "CLOSED"
        _save_cooldown_state()
        bal = get_account_info().get("balance", 0.0)
        send_telegram_message(
            f"<b>[AI EMPIRE] {reason}</b>\nTicket: {ticket}\nNet P/L: ${net_pl:+.2f}\nBalance: ${bal:.2f}"
        )
    TRACKED_POSITIONS = current


def open_trade(direction: str, lot: float, sl: float, tp: float, reason: str = "") -> dict:
    acc = mt5.account_info()
    if not acc or (config.MT5_LOGIN and acc.login != config.MT5_LOGIN):
        return {"success": False, "ticket": 0, "price": 0.0, "error": "Account safety check failed"}
    tick = mt5.symbol_info_tick(config.SYMBOL)
    if tick is None:
        return {"success": False, "ticket": 0, "price": 0.0, "error": "Tick unavailable"}
    price = tick.ask if direction == "BUY" else tick.bid
    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": config.SYMBOL,
        "volume": lot,
        "type": mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": 20,
        "magic": config.MAGIC_NUMBER,
        "comment": f"EMPIRE|{reason[:22]}",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": _get_filling_mode(config.SYMBOL),
    }
    res = mt5.order_send(req)
    if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
        err = str(mt5.last_error()) if res is None else f"{res.retcode}: {res.comment}"
        logger.error(f"Order failed: {err}")
        return {"success": False, "ticket": 0, "price": 0.0, "error": err}
    send_telegram_message(
        f"<b>[AI EMPIRE] {direction} OPENED</b>\nPrice: {res.price} | Lot: {lot}\nSL: {sl} | TP: {tp}\n{reason}"
    )
    return {"success": True, "ticket": res.order, "price": res.price, "error": ""}


def close_position(ticket: int, volume: float | None = None) -> bool:
    pos_list = mt5.positions_get(ticket=ticket)
    if not pos_list:
        return False
    pos = pos_list[0]
    tick = mt5.symbol_info_tick(pos.symbol)
    if tick is None:
        return False
    lot = volume if volume is not None else pos.volume
    close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
    close_px = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
    res = mt5.order_send({
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": pos.symbol,
        "volume": lot,
        "type": close_type,
        "position": ticket,
        "price": close_px,
        "deviation": 20,
        "magic": config.MAGIC_NUMBER,
        "comment": "EMPIRE|Close",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": _get_filling_mode(pos.symbol),
    })
    return bool(res and res.retcode == mt5.TRADE_RETCODE_DONE)


def close_all_positions(symbol: str = config.SYMBOL) -> bool:
    bot_pos = [p for p in get_open_positions(symbol) if p.magic == config.MAGIC_NUMBER]
    return all(close_position(p.ticket) for p in bot_pos) if bot_pos else True


def has_open_position(symbol: str = config.SYMBOL) -> bool:
    bot_pos = [p for p in get_open_positions(symbol) if p.magic == config.MAGIC_NUMBER]
    return len(bot_pos) >= config.MAX_OPEN_TRADES


def get_position_pnl(symbol: str = config.SYMBOL) -> float:
    return sum(p.profit for p in get_open_positions(symbol) if p.magic == config.MAGIC_NUMBER)


def log_trade(direction: str, lot: float, entry: float, sl: float, tp: float, ticket: int, boss_res: dict, reason: str) -> None:
    path = config.TRADE_LOG_CSV
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(["timestamp", "ticket", "direction", "lot", "entry", "sl", "tp", "boss_conf", "alpha_dir", "defense_surv", "portfolio_run", "heads", "top_citizens", "reason"])
        w.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ticket, direction, lot, entry, sl, tp,
            boss_res.get("confidence", 0), boss_res.get("alpha_dir", 0),
            boss_res.get("defense_survival", 0), boss_res.get("portfolio_runner", 0),
            json.dumps(boss_res.get("heads", {})),
            json.dumps(boss_res.get("top_citizens", [])),
            reason,
        ])
