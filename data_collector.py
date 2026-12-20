# ============================================================
#   AI Gold Empire - Data Collector & Compact Multi-TF Cache
#   Stores ONLY native M1/M5/M15/M30/H1/H4/D1 bars (float32 OHLC)
#   (~40-60 MB instead of 482 MB duplicated M1-aligned tables).
#   Causal alignment is performed on the fly via np.searchsorted.
# ============================================================

import logging
import os
import pickle
import time
from datetime import datetime, timedelta

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

TF_LIST = ("M1", "M5", "M15", "M30", "H1", "H4", "D1")
TF_SECONDS = {
    "M1": 60,
    "M5": 300,
    "M15": 900,
    "M30": 1800,
    "H1": 3600,
    "H4": 14400,
    "D1": 86400,
}

# Intra-M15 live cache so M1 cycles don't re-fetch HTF bars every minute
_HTF_LIVE_CACHE: dict = {"m15_key": None, "frames": None}


def _resolve_mt5_path() -> str:
    path = getattr(config, "MT5_PATH", "")
    if not path:
        return ""
    if not path.lower().endswith(".exe"):
        return os.path.join(path, "terminal64.exe")
    return path


def connect_mt5(use_current_terminal: bool = False) -> bool:
    """Connects to MT5 with strict account verification when login is configured."""
    mt5_path = _resolve_mt5_path()
    init_kwargs = {"timeout": 30000}
    if mt5_path:
        init_kwargs["path"] = mt5_path
    if not use_current_terminal and config.MT5_LOGIN:
        init_kwargs["login"] = config.MT5_LOGIN
        init_kwargs["password"] = config.MT5_PASSWORD
        init_kwargs["server"] = config.MT5_SERVER

    init_ok = mt5.initialize(**init_kwargs)
    if not init_ok:
        init_ok = mt5.initialize(path=mt5_path, timeout=30000) if mt5_path else mt5.initialize(timeout=30000)
    if not init_ok:
        logger.error(f"MT5 initialize failed: {mt5.last_error()}")
        return False

    if not use_current_terminal and config.MT5_LOGIN:
        info = mt5.account_info()
        if info is None or info.login != config.MT5_LOGIN:
            ok = mt5.login(
                login=config.MT5_LOGIN,
                password=config.MT5_PASSWORD,
                server=config.MT5_SERVER,
            )
            if not ok:
                logger.error(f"MT5 login failed: {mt5.last_error()}")
                mt5.shutdown()
                return False

    info = mt5.account_info()
    if info is None:
        logger.error("Failed to retrieve MT5 account info.")
        mt5.shutdown()
        return False

    if not use_current_terminal and config.MT5_LOGIN and info.login != config.MT5_LOGIN:
        logger.critical(
            f"SAFETY MISMATCH: connected={info.login}, expected={config.MT5_LOGIN}. Aborting."
        )
        mt5.shutdown()
        return False

    mt5.symbol_select(config.SYMBOL, True)
    logger.info(
        f"MT5 Connected | Account: {info.login} ({info.server}) | Balance: {info.balance:.2f} {info.currency}"
    )
    return True


def disconnect_mt5() -> None:
    mt5.shutdown()


def get_timeframe_const(tf_str: str):
    mapping = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }
    return mapping.get(tf_str.upper(), mt5.TIMEFRAME_M1)


def _normalize_frame(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Normalizes column names to clean open/high/low/close/volume/spread float32/float64."""
    rename_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl.startswith("open"):
            rename_map[c] = "open"
        elif cl.startswith("high"):
            rename_map[c] = "high"
        elif cl.startswith("low"):
            rename_map[c] = "low"
        elif cl.startswith("close"):
            rename_map[c] = "close"
        elif cl.startswith("tick_volume") or cl == "volume":
            rename_map[c] = "volume"
        elif cl.startswith("spread"):
            rename_map[c] = "spread"
    out = df.rename(columns=rename_map).copy()
    keep = ["open", "high", "low", "close", "volume"]
    if "spread" in out.columns:
        keep.append("spread")
    else:
        out["spread"] = 240.0
        keep.append("spread")
    out = out[keep]
    for c in ("open", "high", "low", "close"):
        out[c] = out[c].astype(np.float64)
    out["volume"] = out["volume"].astype(np.float32)
    out["spread"] = out["spread"].astype(np.float32)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def fetch_ohlcv(
    symbol: str = config.SYMBOL,
    timeframe: str = config.TIMEFRAME,
    bars: int = config.EMPIRE_LOOKBACK_M1,
    exclude_forming: bool = False,
) -> pd.DataFrame:
    """Fetches live OHLCV bars from MT5; optionally drops the currently forming bar."""
    tf_key = timeframe.upper()
    tf_const = get_timeframe_const(tf_key)
    req_bars = bars + 1 if exclude_forming else bars
    rates = mt5.copy_rates_from_pos(symbol, tf_const, 0, req_bars)
    if rates is None or len(rates) == 0:
        logger.error(f"No data received for {symbol} {tf_key}")
        return pd.DataFrame()

    last_epoch = int(rates[-1]["time"])
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df.set_index("time", inplace=True)
    df = _normalize_frame(df, tf_key)

    if exclude_forming and len(df) > 1:
        tf_sec = TF_SECONDS.get(tf_key, 60)
        tick = mt5.symbol_info_tick(symbol)
        ref_epoch = int(tick.time) if tick else int(time.time())
        cur_bar_epoch = (ref_epoch // tf_sec) * tf_sec
        if last_epoch >= cur_bar_epoch:
            df = df.iloc[:-1]
        if len(df) > bars:
            df = df.iloc[-bars:]
    return df


def fetch_live_mtf_bundle(m1_last_epoch: int | None = None) -> dict[str, pd.DataFrame]:
    """Fetches closed M5/M15/M30/H1/H4/D1 bars with per-M15 caching for ultra-fast M1 cycles."""
    m15_key = ((int(m1_last_epoch) + 60) // 900) if m1_last_epoch else int(time.time() // 900)
    if _HTF_LIVE_CACHE["m15_key"] == m15_key and _HTF_LIVE_CACHE["frames"] is not None:
        return _HTF_LIVE_CACHE["frames"]

    bar_counts = {
        "M5": 1500,
        "M15": getattr(config, "SM_BARS_M15", 1200),
        "M30": getattr(config, "SM_BARS_M30", 700),
        "H1": getattr(config, "SM_BARS_H1", 500),
        "H4": getattr(config, "SM_BARS_H4", 300),
        "D1": getattr(config, "SM_BARS_D1", 250),
    }
    frames = {}
    for tf, n_bars in bar_counts.items():
        df_tf = fetch_ohlcv(config.SYMBOL, tf, bars=n_bars, exclude_forming=True)
        if df_tf.empty:
            return {}
        frames[tf] = df_tf

    _HTF_LIVE_CACHE["m15_key"] = m15_key
    _HTF_LIVE_CACHE["frames"] = frames
    return frames


def save_compact_mtf_cache(frames: dict[str, pd.DataFrame], path: str = config.EMPIRE_CACHE_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    compact = {}
    for tf in TF_LIST:
        df = _normalize_frame(frames[tf], tf)
        idx_s = df.index.as_unit("s").asi8.astype(np.int64) if hasattr(df.index, "as_unit") else (df.index.asi8 // 10**9).astype(np.int64)
        compact[tf] = {
            "time_s": idx_s,
            "open": df["open"].to_numpy(dtype=np.float32),
            "high": df["high"].to_numpy(dtype=np.float32),
            "low": df["low"].to_numpy(dtype=np.float32),
            "close": df["close"].to_numpy(dtype=np.float32),
            "volume": df["volume"].to_numpy(dtype=np.float32),
            "spread": df["spread"].to_numpy(dtype=np.float32),
        }
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(compact, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    sz_mb = os.path.getsize(path) / (1024 * 1024)
    logger.info(f"Saved compact MTF cache: {path} ({sz_mb:.2f} MB)")


def load_native_mtf_data(
    start_date: str | None = None,
    end_date: str | None = None,
    refresh_from_mt5: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Loads native M1-D1 DataFrames from compact cache (~45 MB), automatically migrating
    the legacy 482 MB history_cache.pkl if present, or fetching from MT5 if missing.
    Note: Higher TFs keep extra prior warmup history so EMA200/D1/H4 are fully warmed up.
    """
    cache_path = config.EMPIRE_CACHE_PATH
    legacy_path = os.path.join(config.DATA_DIR, "history_cache.pkl")

    if not os.path.exists(cache_path) and os.path.exists(legacy_path) and not refresh_from_mt5:
        logger.info("Migrating legacy 482 MB history_cache.pkl -> compact native MTF cache...")
        with open(legacy_path, "rb") as f:
            raw_all, _ = pickle.load(f)
        save_compact_mtf_cache(raw_all, cache_path)
        try:
            os.remove(legacy_path)
            logger.info("Removed bloated legacy history_cache.pkl.")
        except OSError as e:
            logger.warning(f"Could not remove legacy cache: {e}")

    if not os.path.exists(cache_path) or refresh_from_mt5:
        logger.info("Fetching historical M1-D1 bars from MT5...")
        if not connect_mt5(use_current_terminal=True):
            raise RuntimeError("Could not connect to MT5 to fetch historical bars.")
        try:
            end_dt = datetime.now()
            counts = {
                "M1": 520000,
                "M5": 200000,
                "M15": 100000,
                "M30": 60000,
                "H1": 40000,
                "H4": 12000,
                "D1": 3000,
            }
            fetched = {}
            for tf in TF_LIST:
                rates = mt5.copy_rates_from_pos(config.SYMBOL, get_timeframe_const(tf), 0, counts[tf])
                if rates is None or len(rates) == 0:
                    raise RuntimeError(f"MT5 returned empty rates for {tf}")
                d = pd.DataFrame(rates)
                d["time"] = pd.to_datetime(d["time"], unit="s")
                d.set_index("time", inplace=True)
                fetched[tf] = _normalize_frame(d, tf)
            save_compact_mtf_cache(fetched, cache_path)
        finally:
            disconnect_mt5()

    with open(cache_path, "rb") as f:
        compact = pickle.load(f)

    out: dict[str, pd.DataFrame] = {}
    end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1) if end_date else None
    start_ts = pd.Timestamp(start_date) if start_date else None

    for tf in TF_LIST:
        c = compact[tf]
        idx = pd.to_datetime(c["time_s"], unit="s")
        df = pd.DataFrame(
            {
                "open": c["open"].astype(np.float64),
                "high": c["high"].astype(np.float64),
                "low": c["low"].astype(np.float64),
                "close": c["close"].astype(np.float64),
                "volume": c["volume"].astype(np.float32),
                "spread": c["spread"].astype(np.float32),
            },
            index=idx,
        )
        if tf == "M1":
            if start_ts is not None:
                df = df.loc[start_ts:]
            if end_ts is not None:
                df = df.loc[:end_ts]
        else:
            # Keep full prior warmup history for HTFs, cut strictly at end_ts so zero future leak
            if end_ts is not None:
                df = df.loc[:end_ts]
        out[tf] = df
    return out


def get_current_price(symbol: str = config.SYMBOL) -> dict:
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return {}
    return {
        "bid": tick.bid,
        "ask": tick.ask,
        "spread": round(tick.ask - tick.bid, 5),
        "time": datetime.fromtimestamp(tick.time),
    }


def get_account_info() -> dict:
    info = mt5.account_info()
    if info is None:
        return {}
    return {
        "balance": info.balance,
        "equity": info.equity,
        "margin": info.margin,
        "free_margin": info.margin_free,
        "currency": info.currency,
    }


def get_open_positions(symbol: str = config.SYMBOL) -> list:
    positions = mt5.positions_get(symbol=symbol)
    return list(positions) if positions is not None else []


def get_symbol_info(symbol: str = config.SYMBOL) -> dict:
    info = mt5.symbol_info(symbol)
    if info is None:
        return {}
    return {
        "point": info.point,
        "digits": info.digits,
        "min_lot": info.volume_min,
        "max_lot": info.volume_max,
        "lot_step": info.volume_step,
        "trade_contract_size": info.trade_contract_size,
    }


def check_demand_supply(symbol: str = config.SYMBOL) -> str:
    """Checks DOM orderbook first, falling back to recent 3-min tick imbalance."""
    book_added = mt5.market_book_add(symbol)
    if book_added:
        try:
            book = mt5.market_book_get(symbol)
            if book:
                bids = sum(item.volume_dbl for item in book if item.type == mt5.BOOK_TYPE_BUY)
                asks = sum(item.volume_dbl for item in book if item.type == mt5.BOOK_TYPE_SELL)
                if bids > asks * 1.5:
                    return "HIGH_DEMAND"
                if asks > bids * 1.5:
                    return "HIGH_SUPPLY"
        finally:
            mt5.market_book_release(symbol)

    tick = mt5.symbol_info_tick(symbol)
    end_ts = int(tick.time) + 2 if tick else int(time.time()) + 2
    start_ts = end_ts - 180
    ticks = mt5.copy_ticks_range(symbol, start_ts, end_ts, mt5.COPY_TICKS_ALL)
    if ticks is None or len(ticks) == 0:
        ticks = mt5.copy_ticks_from(symbol, start_ts, 200, mt5.COPY_TICKS_ALL)
    if ticks is not None and len(ticks) > 10:
        df_ticks = pd.DataFrame(ticks).tail(100)
        diffs = df_ticks["ask"].diff().dropna()
        up_t = int((diffs > 0).sum())
        dn_t = int((diffs < 0).sum())
        if up_t + dn_t == 0 and "bid" in df_ticks.columns:
            diffs = df_ticks["bid"].diff().dropna()
            up_t = int((diffs > 0).sum())
            dn_t = int((diffs < 0).sum())
        if up_t > dn_t * 1.5:
            return "HIGH_DEMAND"
        if dn_t > up_t * 1.5:
            return "HIGH_SUPPLY"
    return "NEUTRAL"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    data = load_native_mtf_data(start_date=config.WARMUP_START_DATE, end_date=config.OOS_END_DATE)
    for k, v in data.items():
        print(f"{k}: {len(v):,} rows | {v.index.min()} -> {v.index.max()}")
