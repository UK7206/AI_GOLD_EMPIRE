# ============================================================
#   AI Gold Empire - Position Manager (88%->80% + 13% Runner)
# ============================================================

import json
import logging
import os
import time

import MetaTrader5 as mt5

import config
from data_collector import get_current_price, get_open_positions
from trade_executor import close_position

logger = logging.getLogger(__name__)

_RUNNER_STATE_PATH = os.path.join(config.LOGS_DIR, "runner_state.json")
_RUNNER_STATE: dict = {}
_PARTIAL_CLOSED: set = set()


def _load_state() -> None:
    global _RUNNER_STATE
    try:
        if os.path.exists(_RUNNER_STATE_PATH):
            with open(_RUNNER_STATE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                _RUNNER_STATE = data
    except Exception:
        pass


def _save_state() -> None:
    try:
        with open(_RUNNER_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(_RUNNER_STATE, f)
    except Exception:
        pass


_load_state()


def _modify_sl_tp(ticket: int, symbol: str, new_sl: float, new_tp: float | None = None) -> None:
    sym_info = mt5.symbol_info(symbol)
    digits = getattr(sym_info, "digits", 2) if sym_info else 2
    req = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": ticket,
        "symbol": symbol,
        "sl": round(float(new_sl), digits),
    }
    if new_tp is not None:
        req["tp"] = round(float(new_tp), digits) if new_tp > 0 else 0.0
    else:
        pos = mt5.positions_get(ticket=ticket)
        if pos:
            req["tp"] = pos[0].tp
    res = mt5.order_send(req)
    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
        logger.info(f"Updated SL={req['sl']} TP={req.get('tp')} for ticket {ticket}")


def manage_trailing_stops() -> None:
    positions = [p for p in get_open_positions(config.SYMBOL) if p.magic == config.MAGIC_NUMBER]
    if not positions:
        _PARTIAL_CLOSED.clear()
        if _RUNNER_STATE:
            _RUNNER_STATE.clear()
            _save_state()
        return

    tick = get_current_price(config.SYMBOL)
    if not tick:
        return
    bid, ask = tick["bid"], tick["ask"]
    r_trig = float(config.RUNNER_TRIGGER_PCT)
    r_floor = float(config.RUNNER_SL_FLOOR_PCT)
    r_gap = float(config.RUNNER_TRAIL_GAP_PCT)
    spread_buf = 0.35

    active_keys = {str(p.ticket) for p in positions}
    stale = [k for k in _RUNNER_STATE if k not in active_keys]
    if stale:
        for k in stale:
            _RUNNER_STATE.pop(k, None)
        _save_state()

    for pos in positions:
        tk = str(pos.ticket)
        sym = mt5.symbol_info(pos.symbol)
        digits = getattr(sym, "digits", 2) if sym else 2
        min_step = max(getattr(sym, "point", 0.01) if sym else 0.01, 10 ** (-digits))
        entry, cur_sl, cur_tp = pos.price_open, pos.sl, pos.tp
        st = _RUNNER_STATE.get(tk)

        if cur_tp > 0:
            dist = (cur_tp - entry) if pos.type == mt5.ORDER_TYPE_BUY else (entry - cur_tp)
            if dist <= 0:
                continue
            if not st or abs(st.get("target_dist", 0) - dist) > min_step:
                st = {"orig_tp": float(cur_tp), "target_dist": float(dist), "runner_active": False}
                _RUNNER_STATE[tk] = st
                _save_state()
            total_dist = dist
        elif st and st.get("target_dist", 0) > 0:
            total_dist = float(st["target_dist"])
        else:
            continue

        if pos.type == mt5.ORDER_TYPE_BUY:
            is_runner = bool(st.get("runner_active")) or (bid >= entry + total_dist * r_trig)
            if is_runner:
                if not st.get("runner_active"):
                    st["runner_active"] = True
                    _save_state()
                desired_sl = round(max(entry + total_dist * r_floor, bid - total_dist * r_gap), digits)
                if (desired_sl - cur_sl) >= min_step or cur_tp != 0.0:
                    _modify_sl_tp(pos.ticket, pos.symbol, max(desired_sl, cur_sl), new_tp=(0.0 if cur_tp != 0.0 else None))
            elif bid >= entry + total_dist * 0.80:
                be = round(entry + spread_buf, digits)
                if (be - cur_sl) >= min_step:
                    _modify_sl_tp(pos.ticket, pos.symbol, be)
        else:
            is_runner = bool(st.get("runner_active")) or (ask <= entry - total_dist * r_trig)
            if is_runner:
                if not st.get("runner_active"):
                    st["runner_active"] = True
                    _save_state()
                desired_sl = round(min(entry - total_dist * r_floor, ask + total_dist * r_gap), digits)
                if cur_sl == 0 or (cur_sl - desired_sl) >= min_step or cur_tp != 0.0:
                    new_sl = desired_sl if (cur_sl == 0 or desired_sl < cur_sl) else cur_sl
                    _modify_sl_tp(pos.ticket, pos.symbol, new_sl, new_tp=(0.0 if cur_tp != 0.0 else None))
            elif ask <= entry - total_dist * 0.80:
                be = round(entry - spread_buf, digits)
                if cur_sl == 0 or (cur_sl - be) >= min_step:
                    _modify_sl_tp(pos.ticket, pos.symbol, be)


def manage_time_based_exits() -> None:
    positions = [p for p in get_open_positions(config.SYMBOL) if p.magic == config.MAGIC_NUMBER]
    if not positions:
        return
    tick = mt5.symbol_info_tick(config.SYMBOL)
    now_s = tick.time if tick else time.time()
    for pos in positions:
        st = _RUNNER_STATE.get(str(pos.ticket), {})
        if st.get("runner_active") or pos.tp == 0.0:
            continue
        if now_s - pos.time >= int(config.MAX_HOLD_SECONDS):
            logger.info(f"4H timeout closing ticket {pos.ticket}")
            close_position(pos.ticket)
