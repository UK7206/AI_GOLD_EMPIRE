# ============================================================
#   AI Gold Empire - Risk Manager & Board Constitution Guards
# ============================================================

import logging
import math
from datetime import datetime, timedelta, timezone
import time as _t

import MetaTrader5 as mt5
import pytz

import config
from data_collector import get_account_info, get_symbol_info

logger = logging.getLogger(__name__)


def calculate_lot_size(atr: float, symbol: str = config.SYMBOL) -> float:
    account = get_account_info()
    sym_info = get_symbol_info(symbol)
    if not account or not sym_info:
        return config.MIN_LOT
    balance = account["balance"]
    point = sym_info["point"]
    lot_step = sym_info["lot_step"]
    contract_size = sym_info.get("trade_contract_size", 100)
    sl_points = (atr * config.ATR_SL_MULT) / point if point > 0 else 0
    risk_amount = balance * (config.RISK_PERCENT / 100.0)
    pip_value_per_lot = point * contract_size
    lot = risk_amount / (sl_points * pip_value_per_lot) if (sl_points > 0 and pip_value_per_lot > 0) else config.MIN_LOT
    lot = math.floor(lot / lot_step) * lot_step
    return max(config.MIN_LOT, min(config.MAX_LOT, round(lot, 2)))


def calculate_sl_tp(entry_price: float, direction: str, atr: float) -> dict:
    sl_dist = atr * config.ATR_SL_MULT
    tp_dist = atr * config.ATR_TP_MULT
    if direction == "BUY":
        sl, tp = round(entry_price - sl_dist, 2), round(entry_price + tp_dist, 2)
    else:
        sl, tp = round(entry_price + sl_dist, 2), round(entry_price - tp_dist, 2)
    return {
        "sl": sl,
        "tp": tp,
        "sl_dist": round(sl_dist, 2),
        "tp_dist": round(tp_dist, 2),
        "rr_ratio": round(tp_dist / sl_dist, 2) if sl_dist > 0 else 0.0,
    }


def check_htf_trend_bias(direction: str) -> tuple[bool, str]:
    if not getattr(config, "HTF_FILTER_ENABLED", True):
        return True, "HTF Filter Disabled"
    try:
        from data_collector import fetch_ohlcv
        df_h1 = fetch_ohlcv(timeframe="H1", bars=250, exclude_forming=True)
        if df_h1 is None or len(df_h1) < 200:
            return True, "Insufficient H1 bars"
        ema200 = df_h1["close"].ewm(span=200, adjust=False).mean()
        diff_pts = float(df_h1["close"].iloc[-1] - ema200.iloc[-1])
        if abs(diff_pts) < 2.0:
            return True, f"HTF Neutral ({diff_pts:+.1f})"
        if direction == "SELL" and diff_pts > 0:
            return False, f"HTF BLOCKED: SELL vs H1 BULL (+{diff_pts:.1f})"
        if direction == "BUY" and diff_pts < 0:
            return False, f"HTF BLOCKED: BUY vs H1 BEAR ({diff_pts:.1f})"
        return True, f"HTF Aligned ({diff_pts:+.1f})"
    except Exception as e:
        return True, f"HTF check error ({e})"


def check_session_allowed(now_dt=None) -> tuple[bool, str]:
    if not getattr(config, "SESSION_FILTER_ENABLED", True):
        return True, "Session Filter Disabled"
    ist = pytz.timezone("Asia/Kolkata")
    if now_dt is None:
        now_dt = datetime.now(ist)
    elif now_dt.tzinfo is None:
        now_dt = ist.localize(now_dt)
    else:
        now_dt = now_dt.astimezone(ist)
    hhmm = now_dt.hour * 100 + now_dt.minute
    ok = (1500 <= hhmm < 1930) or (2000 <= hhmm < 2330) or (30 <= hhmm < 300)
    if not ok:
        return False, f"SESSION BLOCKED: {now_dt.strftime('%H:%M')} IST outside peak alpha windows"
    return True, f"Session OK ({now_dt.strftime('%H:%M')} IST)"


def check_daily_loss_limit() -> tuple[bool, str]:
    max_loss = float(getattr(config, "MAX_DAILY_LOSS", 20.0))
    try:
        ist = pytz.timezone("Asia/Kolkata")
        now_ist = datetime.now(timezone.utc).astimezone(ist)
        tick = mt5.symbol_info_tick(config.SYMBOL)
        server_offset = 0
        if tick and tick.time:
            raw_diff = tick.time - _t.time()
            if abs(raw_diff) > 300:
                server_offset = int(round(raw_diff / 1800.0) * 1800)
        deals = mt5.history_deals_get(datetime.now() - timedelta(hours=48), datetime.now() + timedelta(hours=24))
        if deals is None:
            return False, f"Daily loss check unavailable ({mt5.last_error()}) — fail closed"
        today_deals = [
            d for d in deals
            if d.entry in (1, 3)
            and d.magic == config.MAGIC_NUMBER
            and datetime.fromtimestamp(d.time - server_offset, tz=timezone.utc).astimezone(ist).date() == now_ist.date()
        ]
        pnl = sum(d.profit + d.commission + d.swap + d.fee for d in today_deals)
        if pnl <= -max_loss:
            return False, f"DAILY CIRCUIT BREAKER: ${pnl:.2f} <= -${max_loss:.2f}"
        return True, f"Daily P&L OK: ${pnl:.2f}"
    except Exception as e:
        return False, f"Daily loss check error ({e}) — fail closed"


def validate_trade(direction: str, lot: float, sl: float, tp: float, entry: float) -> bool:
    ok_pnl, pnl_msg = check_daily_loss_limit()
    if not ok_pnl:
        logger.warning(pnl_msg)
        return False
    ok_sess, sess_msg = check_session_allowed()
    if not ok_sess:
        logger.warning(sess_msg)
        return False
    ok_htf, htf_msg = check_htf_trend_bias(direction)
    if not ok_htf:
        logger.warning(htf_msg)
        return False
    tick = mt5.symbol_info_tick(config.SYMBOL)
    if tick:
        sp = round(tick.ask - tick.bid, 4)
        if sp > float(config.MAX_SPREAD_POINTS):
            logger.warning(f"SPREAD BLOCKED: {sp:.2f} > {config.MAX_SPREAD_POINTS:.2f}")
            return False
    if direction not in ("BUY", "SELL") or lot < config.MIN_LOT or sl <= 0 or tp <= 0:
        return False
    if abs(entry - sl) > float(config.MAX_SL_POINTS):
        logger.warning(f"HARD CAP SL BLOCKED: {abs(entry - sl):.2f} > {config.MAX_SL_POINTS:.2f}")
        return False
    if direction == "BUY" and (sl >= entry or tp <= entry):
        return False
    if direction == "SELL" and (sl <= entry or tp >= entry):
        return False
    return True
