# ============================================================
#   AI Gold Empire - Causal SM Levels v6 State & Guard
#   Exact parity with GOLD BOT HYBRID/sm_levels_hybrid.py:
#   - Daily + 4H EMA(20/50) Trend GPS
#   - 1H/30m Pivot S/R + Close-Flip Zones
#   - MID Fib (0.50-0.618) Retracement Zone
#   - Fast causal batch series (`compute_sm_levels_series`) for
#     bit-accurate historical-to-live feature parity!
# ============================================================

from collections import deque
from dataclasses import dataclass
import json
import logging
import os
import time

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

_HYBRID_STATE_PATH = os.path.join(config.LOGS_DIR, "hybrid_state.json")
_LAST_LOGGED_MODE: str | None = None


@dataclass
class Zone:
    top: float
    bot: float
    is_res: bool
    flipped: bool
    tf: int
    created_time: int


@dataclass
class MidZone:
    active: bool
    is_sell: bool
    fib_bot: float
    fib_top: float
    conf: int


def _load_hybrid_state() -> dict:
    try:
        if os.path.exists(_HYBRID_STATE_PATH):
            with open(_HYBRID_STATE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {
                "peak_balance": float(data.get("peak_balance", 0.0)),
                "active_mode": str(data.get("active_mode", "SHIELD")),
            }
    except Exception:
        pass
    return {"peak_balance": 0.0, "active_mode": "SHIELD"}


def _save_hybrid_state(state: dict) -> None:
    try:
        os.makedirs(os.path.dirname(_HYBRID_STATE_PATH), exist_ok=True)
        tmp = _HYBRID_STATE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp, _HYBRID_STATE_PATH)
    except Exception:
        pass


def get_active_hybrid_mode(current_balance: float) -> tuple[str, float, float]:
    global _LAST_LOGGED_MODE
    cfg_mode = str(getattr(config, "HYBRID_MODE", "AUTO")).upper().strip()
    dd_thresh = float(getattr(config, "HYBRID_DD_SWITCH_PCT", 25.0))
    state = _load_hybrid_state()
    peak = state["peak_balance"]
    bal = float(current_balance) if current_balance and current_balance > 0 else peak
    if bal > 0 and (peak <= 0 or bal > peak):
        peak = bal
    dd_pct = ((peak - bal) / peak * 100.0) if peak > 0 else 0.0
    if cfg_mode == "SNIPER":
        active = "SNIPER"
    elif cfg_mode == "SHIELD":
        active = "SHIELD"
    else:
        active = "SNIPER" if dd_pct >= dd_thresh else "SHIELD"
    if peak != state["peak_balance"] or active != state["active_mode"]:
        _save_hybrid_state({"peak_balance": round(peak, 2), "active_mode": active})
    if _LAST_LOGGED_MODE is not None and _LAST_LOGGED_MODE != active and cfg_mode == "AUTO":
        logger.warning(f"HYBRID AUTO SWITCH: {_LAST_LOGGED_MODE} -> {active} (DD={dd_pct:.1f}%)")
    _LAST_LOGGED_MODE = active
    return active, peak, dd_pct


def _df_to_epoch_arrays(df: pd.DataFrame):
    if "time" in df.columns:
        t = df["time"].to_numpy(dtype=np.int64)
    elif isinstance(df.index, pd.DatetimeIndex):
        idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
        t = idx.as_unit("s").asi8.astype(np.int64) if hasattr(idx, "as_unit") else (idx.asi8 // 10**9).astype(np.int64)
    else:
        t = np.arange(len(df), dtype=np.int64)
    return (
        t,
        df["open"].to_numpy(dtype=np.float64),
        df["high"].to_numpy(dtype=np.float64),
        df["low"].to_numpy(dtype=np.float64),
        df["close"].to_numpy(dtype=np.float64),
    )


def pine_ema(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < length or length <= 0:
        return out
    alpha = 2.0 / (length + 1.0)
    prev = float(np.mean(src[:length]))
    out[length - 1] = prev
    for i in range(length, n):
        prev = alpha * float(src[i]) + (1.0 - alpha) * prev
        out[i] = prev
    return out


def pine_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < length or length <= 0:
        return out
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    alpha = 1.0 / length
    rma = float(np.mean(tr[:length]))
    out[length - 1] = rma
    for i in range(length, n):
        rma = alpha * float(tr[i]) + (1.0 - alpha) * rma
        out[i] = rma
    return out


def pine_pivots(high: np.ndarray, low: np.ndarray, left: int, right: int):
    n = len(high)
    ph = np.full(n, np.nan, dtype=np.float64)
    pl = np.full(n, np.nan, dtype=np.float64)
    for i in range(left + right, n):
        p = i - right
        hv = high[p]
        is_ph = True
        for k in range(p - left, p):
            if high[k] >= hv:
                is_ph = False
                break
        if is_ph:
            for k in range(p + 1, i + 1):
                if high[k] >= hv:
                    is_ph = False
                    break
        if is_ph:
            ph[i] = hv

        lv = low[p]
        is_pl = True
        for k in range(p - left, p):
            if low[k] <= lv:
                is_pl = False
                break
        if is_pl:
            for k in range(p + 1, i + 1):
                if low[k] <= lv:
                    is_pl = False
                    break
        if is_pl:
            pl[i] = lv
    return ph, pl


def _fast_rolling_extrema_offsets(arr: np.ndarray, window: int, is_max: bool):
    n = len(arr)
    vals = np.empty(n, dtype=np.float64)
    offs = np.empty(n, dtype=np.int32)
    dq: deque[int] = deque()
    for i in range(n):
        v = arr[i]
        if is_max:
            while dq and arr[dq[-1]] <= v:
                dq.pop()
        else:
            while dq and arr[dq[-1]] >= v:
                dq.pop()
        dq.append(i)
        if dq[0] <= i - window:
            dq.popleft()
        vals[i] = arr[dq[0]]
        offs[i] = dq[0] - i
    return vals, offs


def _compute_htf_bias_closed(close: np.ndarray, ema_f: int = 20, ema_s: int = 50) -> np.ndarray:
    e1 = pine_ema(close, ema_f)
    e2 = pine_ema(close, ema_s)
    n = len(close)
    st = np.zeros(n, dtype=np.int8)
    cur = 0
    for i in range(n):
        if not np.isnan(e1[i]) and not np.isnan(e2[i]):
            if close[i] > e2[i] and e1[i] > e2[i]:
                cur = 1
            elif close[i] < e2[i] and e1[i] < e2[i]:
                cur = -1
        st[i] = cur
    return st


def _compute_htf_pivdata(df: pd.DataFrame, piv_len: int = 5):
    t, _, h, l, c = _df_to_epoch_arrays(df)
    ph, pl = pine_pivots(h, l, piv_len, piv_len)
    atr = pine_atr(h, l, c, 14)
    ema20 = pine_ema(c, 20)
    n = len(c)
    ph_t = np.zeros(n, dtype=np.int64)
    pl_t = np.zeros(n, dtype=np.int64)
    for i in range(piv_len * 2, n):
        if not np.isnan(ph[i]):
            ph_t[i] = t[i - piv_len]
        if not np.isnan(pl[i]):
            pl_t[i] = t[i - piv_len]
    return t, ph, ph_t, pl, pl_t, atr, c, ema20


def compute_sm_levels_series(
    df_m1: pd.DataFrame,
    df_m15: pd.DataFrame,
    df_m30: pd.DataFrame,
    df_h1: pd.DataFrame,
    df_h4: pd.DataFrame,
    df_d1: pd.DataFrame,
) -> pd.DataFrame:
    """
    Strictly causal SM Levels v6 feature generator across the entire M1 DataFrame.
    Steps zones/flips/MID-Fib causally at every M15 bar close (`t15[i] + 900 <= m1_close_t`),
    guaranteeing exact historical-to-live parity with `build_latest_sm_snapshot`.
    """
    t15, _, h15, l15, c15 = _df_to_epoch_arrays(df_m15)
    t4, _, _, _, c4 = _df_to_epoch_arrays(df_h4)
    td1, _, _, _, cd1 = _df_to_epoch_arrays(df_d1)
    t60, ph60_a, ph60T_a, pl60_a, pl60T_a, atr60_a, c60_a, ema60_a = _compute_htf_pivdata(df_h1, 5)
    t30, ph30_a, ph30T_a, pl30_a, pl30T_a, atr30_a, c30_a, _ = _compute_htf_pivdata(df_m30, 5)

    n15 = len(t15)
    close_m15 = t15 + 900
    bias_d_arr = _compute_htf_bias_closed(cd1, 20, 50)
    bias_4_arr = _compute_htf_bias_closed(c4, 20, 50)

    kd1_map = np.searchsorted(td1 + 86400, close_m15, side="right") - 1
    k4_map = np.searchsorted(t4 + 14400, close_m15, side="right") - 1
    k60_map = np.searchsorted(t60 + 3600, close_m15, side="right") - 1
    k30_map = np.searchsorted(t30 + 1800, close_m15, side="right") - 1

    n_w = min(max(int(24 * 3600 / 900), 10), 4000)
    hi_w_arr, hi_off_arr = _fast_rolling_extrema_offsets(h15, n_w, True)
    lo_w_arr, lo_off_arr = _fast_rolling_extrema_offsets(l15, n_w, False)

    # Touch window over 15 closed M15 bars (= 225 mins)
    r_hi_15, _ = _fast_rolling_extrema_offsets(h15, 15, True)
    r_lo_15, _ = _fast_rolling_extrema_offsets(l15, 15, False)

    # Per-M15 state arrays (all causal as of M15 close = t15[i] + 900)
    s_bd1 = np.zeros(n15, dtype=np.float32)
    s_b4h = np.zeros(n15, dtype=np.float32)
    s_trend = np.zeros(n15, dtype=np.float32)
    s_atr1h = np.full(n15, np.nan, dtype=np.float64)
    s_dist_sup = np.full(n15, 8.0, dtype=np.float32)
    s_dist_res = np.full(n15, 8.0, dtype=np.float32)
    s_at_sup = np.zeros(n15, dtype=np.float32)
    s_at_res = np.zeros(n15, dtype=np.float32)
    s_at_flip_sup = np.zeros(n15, dtype=np.float32)
    s_at_flip_res = np.zeros(n15, dtype=np.float32)
    s_at_mid_buy = np.zeros(n15, dtype=np.float32)
    s_at_mid_sell = np.zeros(n15, dtype=np.float32)
    s_mid_conf = np.zeros(n15, dtype=np.float32)
    s_n_sup = np.zeros(n15, dtype=np.float32)
    s_n_res = np.zeros(n15, dtype=np.float32)
    s_flip_sup_dist = np.full(n15, 8.0, dtype=np.float32)
    s_flip_res_dist = np.full(n15, 8.0, dtype=np.float32)
    s_h1_ema20_dist = np.zeros(n15, dtype=np.float32)

    zones: list[Zone] = []
    zone_mult = 0.35
    max_zones_side = 3
    flip_buf = 0.10

    def add_zone(px: float, is_res: bool, ctime: int, atrv: float, tf_min: int):
        thick = atrv * zone_mult
        zt = px if is_res else px + thick
        zb = px - thick if is_res else px
        tol = atrv * 0.15
        dup = False
        for idx_z in range(len(zones) - 1, -1, -1):
            e = zones[idx_z]
            if zb - tol <= e.top and zt + tol >= e.bot:
                if e.tf < tf_min:
                    zones.pop(idx_z)
                else:
                    dup = True
        if not dup:
            zones.append(Zone(zt, zb, is_res, False, tf_min, ctime))
            same = 0
            oldest = -1
            for j, z in enumerate(zones):
                if z.tf == tf_min and z.is_res == is_res:
                    same += 1
                    if oldest == -1:
                        oldest = j
            if same > max_zones_side and oldest >= 0:
                zones.pop(oldest)

    prev_ph60T = 0
    prev_pl60T = 0
    prev_ph30T = 0
    prev_pl30T = 0
    bucket60 = t15 // 3600
    bucket30 = t15 // 1800

    for i in range(n15):
        k60 = int(k60_map[i])
        k30 = int(k30_map[i])
        kd1 = int(kd1_map[i])
        k4 = int(k4_map[i])

        ph60 = ph60_a[k60] if k60 >= 0 else np.nan
        ph60T = int(ph60T_a[k60]) if k60 >= 0 else 0
        pl60 = pl60_a[k60] if k60 >= 0 else np.nan
        pl60T = int(pl60T_a[k60]) if k60 >= 0 else 0
        pa60 = atr60_a[k60] if k60 >= 0 else np.nan
        hc60 = c60_a[k60] if k60 >= 0 else np.nan

        ph30 = ph30_a[k30] if k30 >= 0 else np.nan
        ph30T = int(ph30T_a[k30]) if k30 >= 0 else 0
        pl30 = pl30_a[k30] if k30 >= 0 else np.nan
        pl30T = int(pl30T_a[k30]) if k30 >= 0 else 0
        pa30 = atr30_a[k30] if k30 >= 0 else np.nan
        hc30 = c30_a[k30] if k30 >= 0 else np.nan

        new60 = i > 0 and bucket60[i] != bucket60[i - 1]
        new30 = i > 0 and bucket30[i] != bucket30[i - 1]

        if ph60T > 0 and ph60T != prev_ph60T and not np.isnan(ph60):
            add_zone(float(ph60), True, ph60T, 0.0 if np.isnan(pa60) else float(pa60), 60)
        if pl60T > 0 and pl60T != prev_pl60T and not np.isnan(pl60):
            add_zone(float(pl60), False, pl60T, 0.0 if np.isnan(pa60) else float(pa60), 60)
        if ph30T > 0 and ph30T != prev_ph30T and not np.isnan(ph30):
            add_zone(float(ph30), True, ph30T, 0.0 if np.isnan(pa30) else float(pa30), 30)
        if pl30T > 0 and pl30T != prev_pl30T and not np.isnan(pl30):
            add_zone(float(pl30), False, pl30T, 0.0 if np.isnan(pa30) else float(pa30), 30)

        prev_ph60T, prev_pl60T = ph60T, pl60T
        prev_ph30T, prev_pl30T = ph30T, pl30T

        if (new60 or new30) and zones:
            for zz in zones:
                if (zz.tf == 60 and new60) or (zz.tf == 30 and new30):
                    hcv = hc60 if zz.tf == 60 else hc30
                    cav = pa60 if zz.tf == 60 else pa30
                    buf = (0.0 if np.isnan(cav) else float(cav)) * flip_buf
                    if not np.isnan(hcv):
                        if zz.is_res and hcv > zz.top + buf:
                            zz.is_res = False
                            zz.flipped = True
                        elif (not zz.is_res) and hcv < zz.bot - buf:
                            zz.is_res = True
                            zz.flipped = True

        b_d = int(bias_d_arr[kd1]) if kd1 >= 0 else 0
        b_4 = int(bias_4_arr[k4]) if k4 >= 0 else 0
        s_bd1[i] = b_d
        s_b4h[i] = b_4
        s_trend[i] = b_4 if b_d == b_4 else 0

        atr_1h = float(atr60_a[k60]) if (k60 >= 0 and np.isfinite(atr60_a[k60])) else np.nan
        s_atr1h[i] = atr_1h
        if not np.isfinite(atr_1h) or atr_1h <= 0:
            continue
        atr_safe = max(0.1, atr_1h)
        cur_c = float(c15[i])
        ema1 = float(ema60_a[k60]) if (k60 >= 0 and np.isfinite(ema60_a[k60])) else cur_c
        s_h1_ema20_dist[i] = np.clip((cur_c - ema1) / atr_safe, -10.0, 10.0)

        roll_hi = float(r_hi_15[i])
        roll_lo = float(r_lo_15[i])
        z_buf = 0.30 * atr_safe

        min_sup = 8.0
        min_res = 8.0
        min_fsup = 8.0
        min_fres = 8.0
        n_sup = 0
        n_res = 0
        at_sup = 0.0
        at_res = 0.0
        at_fsup = 0.0
        at_fres = 0.0

        for zz in zones:
            if not zz.is_res:
                n_sup += 1
                if cur_c >= zz.bot - 0.5 * atr_safe:
                    d = max(0.0, (cur_c - zz.top) / atr_safe)
                    if d < min_sup:
                        min_sup = d
                    if zz.flipped and d < min_fsup:
                        min_fsup = d
                if (roll_lo <= zz.top) and (roll_hi >= zz.bot - z_buf) and (cur_c > zz.bot):
                    at_sup = 1.0
                    if zz.flipped:
                        at_fsup = 1.0
            else:
                n_res += 1
                if cur_c <= zz.top + 0.5 * atr_safe:
                    d = max(0.0, (zz.bot - cur_c) / atr_safe)
                    if d < min_res:
                        min_res = d
                    if zz.flipped and d < min_fres:
                        min_fres = d
                if (roll_hi >= zz.bot) and (roll_lo <= zz.top + z_buf) and (cur_c < zz.top):
                    at_res = 1.0
                    if zz.flipped:
                        at_fres = 1.0

        if i > n_w:
            hi_w = float(hi_w_arr[i])
            lo_w = float(lo_w_arr[i])
            leg_sz = hi_w - lo_w
            if leg_sz >= 2.0 * atr_1h:
                mid_dn = bool(hi_off_arr[i] < lo_off_arr[i])
                mid_fb = (lo_w + 0.50 * leg_sz) if mid_dn else (hi_w - 0.618 * leg_sz)
                mid_ft = (lo_w + 0.618 * leg_sz) if mid_dn else (hi_w - 0.50 * leg_sz)
                ahead = (cur_c <= mid_ft) if mid_dn else (cur_c >= mid_fb)
                if ahead:
                    tol_m = atr_1h * 0.3
                    mid_ema = (not np.isnan(ema1)) and (mid_fb - tol_m <= ema1 <= mid_ft + tol_m)
                    mid_zone = any(zz.bot <= mid_ft + tol_m and zz.top >= mid_fb - tol_m for zz in zones)
                    conf = 1 + int(mid_ema) + int(mid_zone)
                    s_mid_conf[i] = conf
                    if mid_dn:
                        if (roll_hi >= mid_fb) and (roll_lo <= mid_ft + z_buf) and (cur_c < mid_ft):
                            s_at_mid_sell[i] = 1.0
                    else:
                        if (roll_lo <= mid_ft) and (roll_hi >= mid_fb - z_buf) and (cur_c > mid_fb):
                            s_at_mid_buy[i] = 1.0

        s_dist_sup[i] = min(8.0, min_sup)
        s_dist_res[i] = min(8.0, min_res)
        s_flip_sup_dist[i] = min(8.0, min_fsup)
        s_flip_res_dist[i] = min(8.0, min_fres)
        s_at_sup[i] = at_sup
        s_at_res[i] = at_res
        s_at_flip_sup[i] = at_fsup
        s_at_flip_res[i] = at_fres
        s_n_sup[i] = n_sup
        s_n_res[i] = n_res

    # Map strictly closed M15 state (t15 + 900) onto M1 bar close (t_m1 + 60)
    t_m1, _, _, _, _ = _df_to_epoch_arrays(df_m1)
    m1_close_t = t_m1 + 60
    idx_map = np.searchsorted(close_m15, m1_close_t, side="right") - 1
    valid = idx_map >= 0
    safe_idx = np.clip(idx_map, 0, max(0, n15 - 1))

    def _align(arr, default=0.0):
        res = arr[safe_idx].astype(np.float32)
        if not np.all(valid):
            res = np.where(valid, res, default).astype(np.float32)
        return res

    atr_1h_al = _align(s_atr1h, default=0.0)
    d_sup = _align(s_dist_sup, default=8.0)
    d_res = _align(s_dist_res, default=8.0)
    wall_min = float(getattr(config, "HYBRID_WALL_MIN_ATR", 0.35))

    return pd.DataFrame(
        {
            "sm_bias_d1": _align(s_bd1),
            "sm_bias_4h": _align(s_b4h),
            "sm_trend_dir": _align(s_trend),
            "sm_atr_1h": atr_1h_al,
            "sm_dist_sup_atr": d_sup,
            "sm_dist_res_atr": d_res,
            "sm_dist_sup_flip_atr": _align(s_flip_sup_dist, default=8.0),
            "sm_dist_res_flip_atr": _align(s_flip_res_dist, default=8.0),
            "sm_at_sup": _align(s_at_sup),
            "sm_at_res": _align(s_at_res),
            "sm_at_flip_sup": _align(s_at_flip_sup),
            "sm_at_flip_res": _align(s_at_flip_res),
            "sm_at_mid_buy": _align(s_at_mid_buy),
            "sm_at_mid_sell": _align(s_at_mid_sell),
            "sm_mid_conf": _align(s_mid_conf),
            "sm_n_sup_zones": _align(s_n_sup),
            "sm_n_res_zones": _align(s_n_res),
            "sm_clean_air_buy": (d_res >= max(0.8, wall_min * 2.0)).astype(np.float32),
            "sm_clean_air_sell": (d_sup >= max(0.8, wall_min * 2.0)).astype(np.float32),
            "sm_near_sup_wall": (d_sup <= 0.6).astype(np.float32),
            "sm_near_res_wall": (d_res <= 0.6).astype(np.float32),
            "sm_h1_ema20_dist": _align(s_h1_ema20_dist),
        },
        index=df_m1.index,
    )


def evaluate_sm_hybrid_from_row(direction: str, row: dict | pd.Series, current_balance: float) -> tuple[bool, dict, str]:
    """Live/backtest SM Levels v6 guard using the already-computed causal feature row."""
    active_mode, peak_bal, dd_pct = get_active_hybrid_mode(current_balance)
    b_d = int(round(float(row.get("sm_bias_d1", 0))))
    b_4 = int(round(float(row.get("sm_bias_4h", 0))))
    trend_dir = int(round(float(row.get("sm_trend_dir", 0))))
    d_sup = float(row.get("sm_dist_sup_atr", 8.0))
    d_res = float(row.get("sm_dist_res_atr", 8.0))
    at_sup = bool(row.get("sm_at_sup", 0) > 0.5 or row.get("sm_at_mid_buy", 0) > 0.5)
    at_res = bool(row.get("sm_at_res", 0) > 0.5 or row.get("sm_at_mid_sell", 0) > 0.5)
    dir_int = 1 if direction == "BUY" else -1
    strict_trend = bool(getattr(config, "HYBRID_STRICT_TREND", True))
    wall_min = float(getattr(config, "HYBRID_WALL_MIN_ATR", 0.35))

    details = {
        "active_mode": active_mode,
        "peak_balance": round(peak_bal, 2),
        "dd_pct": round(dd_pct, 2),
        "bias_d1": b_d,
        "bias_4h": b_4,
        "trend_dir": trend_dir,
        "dist_sup_atr": round(d_sup, 2),
        "dist_res_atr": round(d_res, 2),
        "at_sup": at_sup,
        "at_res": at_res,
    }

    if strict_trend and trend_dir != dir_int:
        return False, details, f"SM TREND BLOCKED ({active_mode}): {direction} vs D1={b_d:+d}/4H={b_4:+d}"

    if active_mode == "SNIPER":
        zone_ok = at_sup if direction == "BUY" else at_res
        if not zone_ok:
            return False, details, f"SM SNIPER WAIT (DD={dd_pct:.1f}%): no zone touch for {direction}"
        return True, details, f"SM SNIPER CONFIRMED ({direction} | D1={b_d:+d}/4H={b_4:+d})"

    wall_gap = d_res if direction == "BUY" else d_sup
    if wall_gap < wall_min:
        return False, details, f"SM WALL BLOCKED: {direction} wall gap {wall_gap:.2f} < {wall_min:.2f} ATR"
    return True, details, f"SM SHIELD PASSED ({direction} | WallGap={wall_gap:.2f} ATR | D1={b_d:+d}/4H={b_4:+d})"


def evaluate_sm_hybrid(
    direction: str,
    df_m1_closed: pd.DataFrame,
    current_balance: float,
    mtf_dfs: dict | None = None,
) -> tuple[bool, dict, str]:
    """Live wrapper calling compute_sm_levels_series on the latest closed M1 bar."""
    if mtf_dfs is None:
        from data_collector import fetch_live_mtf_bundle
        t_m1, _, _, _, _ = _df_to_epoch_arrays(df_m1_closed)
        mtf_dfs = fetch_live_mtf_bundle(m1_last_epoch=int(t_m1[-1]) if len(t_m1) else None)
    if not mtf_dfs:
        return False, {"active_mode": "SHIELD"}, "SM Hybrid HTF frames unavailable"

    sm_df = compute_sm_levels_series(
        df_m1_closed.tail(5),
        mtf_dfs["M15"], mtf_dfs["M30"], mtf_dfs["H1"], mtf_dfs["H4"], mtf_dfs["D1"],
    )
    return evaluate_sm_hybrid_from_row(direction, sm_df.iloc[-1], current_balance)
