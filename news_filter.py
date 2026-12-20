# ============================================================
#   AI Gold Bot - News Filter (Forex Factory + Gemini Hybrid)
#   High-impact USD/Gold economic events ke waqt trading rokta hai
#
#   Layers:
#   1. Forex Factory Official Weekly Calendar Feed (Exact DST-aware times)
#   2. Gemini AI Event Classifier (evaluates today's FF events once/day for XAUUSD impact & window)
#   3. Hardcoded Fallback Schedule (offline safety net if FF unreachable)
#
#   Usage:
#       from news_filter import is_news_blackout
#       if is_news_blackout():
#           logger.info("📰 NEWS BLACKOUT — skipping trade")
#           return
# ============================================================

import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime, timedelta
import pytz
import requests

import config

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
#  Settings
# ─────────────────────────────────────────────────────────────
BLACKOUT_BEFORE_MINUTES = 30
BLACKOUT_AFTER_MINUTES  = 15
IST = pytz.timezone('Asia/Kolkata')
UTC = pytz.utc

FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
FF_CACHE_TTL_SEC = 7200       # Refresh Forex Factory calendar every 2 hours (avoid 429 rate limits)
FF_FAIL_TTL_SEC  = 600        # Retry after 10 min on 429/network failure
GEMINI_CACHE_TTL_SEC = 14400  # Re-evaluate today's FF events with Gemini at most once every 4h

_LOG_DIR = os.path.join(getattr(config, "BASE_DIR", os.path.dirname(os.path.abspath(__file__))), "logs")
_FF_DISK_CACHE = os.path.join(_LOG_DIR, "ff_calendar_cache.json")
_GEMINI_DISK_CACHE = os.path.join(_LOG_DIR, "gemini_news_cache.json")

GOLD_MEDIUM_KEYWORDS = [
    'non-farm', 'nfp', 'payroll', 'cpi', 'ppi', 'pce',
    'fomc', 'federal reserve', 'fed ', 'powell', 'interest rate',
    'gdp', 'retail sales', 'ism', 'pmi', 'jobless', 'unemployment',
    'jolts', 'adp', 'treasury',
]

_FF_CACHE = {"ts": 0.0, "fail_ts": 0.0, "events": None}
_GEMINI_NEWS_CACHE = {"date": None, "hash": None, "ts": 0.0, "decisions": {}}


# ─────────────────────────────────────────────────────────────
#  Fallback Schedule (Offline safety net only)
# ─────────────────────────────────────────────────────────────
HARDCODED_NEWS = [
    {'name': 'US NFP (Non-Farm Payroll)', 'day': 'friday',    'week': 1,       'hour_ist': 18, 'minute_ist': 30, 'impact': 'HIGH'},
    {'name': 'US CPI Inflation',          'day': 'tuesday',   'week': 2,       'hour_ist': 18, 'minute_ist': 30, 'impact': 'HIGH'},
    {'name': 'US Jobless Claims',         'day': 'thursday',  'week': 'every', 'hour_ist': 18, 'minute_ist': 30, 'impact': 'MEDIUM'},
    {'name': 'US GDP',                    'day': 'thursday',  'week': -1,      'hour_ist': 18, 'minute_ist': 30, 'impact': 'HIGH'},
    {'name': 'ISM Manufacturing PMI',     'day': 'monday',    'week': 1,       'hour_ist': 19, 'minute_ist': 30, 'impact': 'MEDIUM'},
    {'name': 'US PPI',                    'day': 'wednesday', 'week': 2,       'hour_ist': 18, 'minute_ist': 30, 'impact': 'MEDIUM'},
    {'name': 'Fed Chair Speech',          'day': 'tuesday',   'week': 3,       'hour_ist': 21, 'minute_ist': 30, 'impact': 'HIGH'},
]

DAY_MAP = {
    'monday': 0, 'tuesday': 1, 'wednesday': 2,
    'thursday': 3, 'friday': 4, 'saturday': 5, 'sunday': 6,
}


# ─────────────────────────────────────────────────────────────
#  Layer 1: Forex Factory Live Calendar
# ─────────────────────────────────────────────────────────────
def _parse_ff_raw_items(raw_items: list) -> list[dict]:
    parsed = []
    for item in raw_items:
        country = str(item.get("country", "")).upper()
        impact  = str(item.get("impact", "")).strip()
        title   = str(item.get("title", "")).strip()
        date_s  = str(item.get("date", "")).strip()

        if country not in ("USD", "ALL"):
            continue
        if impact not in ("High", "Medium", "Holiday"):
            continue
        if not date_s or not title:
            continue

        try:
            dt = datetime.fromisoformat(date_s)
            if dt.tzinfo is None:
                dt = UTC.localize(dt)
            dt_ist = dt.astimezone(IST)
        except Exception:
            continue

        parsed.append({
            "title":    title,
            "country":  country,
            "impact":   impact,
            "dt_ist":   dt_ist,
            "forecast": str(item.get("forecast", "") or ""),
            "previous": str(item.get("previous", "") or ""),
        })
    return parsed


def _load_ff_disk_cache() -> tuple[float, list[dict] | None]:
    try:
        if os.path.exists(_FF_DISK_CACHE):
            with open(_FF_DISK_CACHE, "r", encoding="utf-8") as f:
                data = json.load(f)
            ts = float(data.get("ts", 0.0))
            raw = data.get("raw_items")
            if isinstance(raw, list):
                return ts, _parse_ff_raw_items(raw)
    except Exception as e:
        logger.debug(f"Could not load FF disk cache: {e}")
    return 0.0, None


def _save_ff_disk_cache(ts: float, raw_items: list):
    try:
        os.makedirs(_LOG_DIR, exist_ok=True)
        with open(_FF_DISK_CACHE, "w", encoding="utf-8") as f:
            json.dump({"ts": ts, "raw_items": raw_items}, f)
    except Exception as e:
        logger.debug(f"Could not save FF disk cache: {e}")


def _fetch_forex_factory_events() -> list[dict] | None:
    """
    Fetches and caches this week's economic calendar from Forex Factory JSON feed
    (with disk persistence so restarts & 429 rate-limits keep valid weekly data).
    """
    now_ts = time.time()
    if _FF_CACHE["events"] is None:
        disk_ts, disk_events = _load_ff_disk_cache()
        if disk_events is not None:
            _FF_CACHE["ts"] = disk_ts
            _FF_CACHE["events"] = disk_events

    if _FF_CACHE["events"] is not None and (now_ts - _FF_CACHE["ts"]) < FF_CACHE_TTL_SEC:
        return _FF_CACHE["events"]
    if (now_ts - _FF_CACHE["fail_ts"]) < FF_FAIL_TTL_SEC:
        return _FF_CACHE["events"]

    try:
        resp = requests.get(
            FF_CALENDAR_URL,
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0 (compatible; AIGoldBot/1.0)"},
        )
        resp.raise_for_status()
        raw_items = resp.json()
        if not isinstance(raw_items, list):
            raise ValueError("Unexpected Forex Factory JSON format")

        parsed = _parse_ff_raw_items(raw_items)
        _FF_CACHE["events"] = parsed
        _FF_CACHE["ts"] = now_ts
        _save_ff_disk_cache(now_ts, raw_items)
        logger.info(f"📅 Forex Factory calendar synced: {len(parsed)} USD/ALL High-Medium events this week")
        return parsed

    except Exception as e:
        _FF_CACHE["fail_ts"] = now_ts
        logger.warning(f"⚠️ Forex Factory fetch failed: {e}")
        return _FF_CACHE["events"]  # Return disk/memory cache if available, else None


def _is_default_gold_event(ev: dict) -> bool:
    """Deterministic Gold blackout rule for Forex Factory events (fallback/safety floor)."""
    impact = ev["impact"].lower()
    if impact == "high":
        return True
    if impact == "medium":
        t = ev["title"].lower()
        return any(kw in t for kw in GOLD_MEDIUM_KEYWORDS)
    return False


# ─────────────────────────────────────────────────────────────
#  Layer 2: Gemini AI Evaluation of Today's Forex Factory Events
# ─────────────────────────────────────────────────────────────
def _classify_today_with_gemini(today_events: list[dict], today_str: str) -> dict:
    """
    Uses Gemini once per day (or when today's FF event list changes) to classify
    which Forex Factory events pose real XAUUSD spike risk and tune blackout minutes.
    Returns mapping: title -> {"block": bool, "before_min": int, "after_min": int, "gold_impact": str}
    """
    if not today_events:
        return {}

    api_key = getattr(config, "GEMINI_API_KEY", "")
    if not api_key or "YOUR_" in api_key:
        return {}

    payload_sig = hashlib.sha256(
        json.dumps(
            [(e["title"], e["dt_ist"].strftime("%H:%M"), e["impact"], e["forecast"], e["previous"]) for e in today_events],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    now_ts = time.time()
    if _GEMINI_NEWS_CACHE["date"] is None and os.path.exists(_GEMINI_DISK_CACHE):
        try:
            with open(_GEMINI_DISK_CACHE, "r", encoding="utf-8") as f:
                _GEMINI_NEWS_CACHE.update(json.load(f))
        except Exception:
            pass

    if (
        _GEMINI_NEWS_CACHE["date"] == today_str
        and _GEMINI_NEWS_CACHE["hash"] == payload_sig
        and (now_ts - float(_GEMINI_NEWS_CACHE.get("ts", 0.0))) < GEMINI_CACHE_TTL_SEC
    ):
        return _GEMINI_NEWS_CACHE["decisions"]

    try:
        from google import genai
        events_text = "\n".join(
            f"- {e['dt_ist'].strftime('%H:%M IST')} | {e['country']} | FF Impact: {e['impact']} | "
            f"Event: {e['title']} | Forecast: {e['forecast'] or 'N/A'} | Prev: {e['previous'] or 'N/A'}"
            for e in today_events
        )
        prompt = f"""You are a senior XAUUSD (Gold) macro risk analyst.
Evaluate today's ({today_str} IST) Forex Factory economic calendar events for Gold trading blackout protection:

{events_text}

For EACH event above, decide:
- "block": true if the release can cause sudden Gold spikes/spread widening (NFP, CPI, PPI, PCE, FOMC, Fed Chair, GDP, Retail Sales, ISM PMI, Jobless Claims, etc.), false if negligible impact.
- "before_min": integer 15 to 45 (minutes to halt before release).
- "after_min": integer 10 to 30 (minutes to stay halted after release).
- "gold_impact": "HIGH", "MEDIUM", or "LOW".

Respond ONLY with a valid JSON array (no markdown):
[
  {{"title": "<exact Event title>", "block": true, "before_min": 30, "after_min": 15, "gold_impact": "HIGH"}}
]"""

        client = genai.Client(api_key=api_key)
        resp = None
        last_err = None
        for model_name in ("gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-3-flash-preview"):
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                break
            except Exception as me:
                last_err = me
                if "NOT_FOUND" in str(me) or "404" in str(me):
                    continue
                raise
        if resp is None:
            raise last_err
        raw = (resp.text or "").strip()
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            raise ValueError("No JSON array in Gemini news response")

        items = json.loads(match.group())
        decisions = {}
        for it in items:
            title = str(it.get("title", "")).strip()
            if not title:
                continue
            decisions[title] = {
                "block":       bool(it.get("block", False)),
                "before_min":  max(10, min(60, int(it.get("before_min", BLACKOUT_BEFORE_MINUTES)))),
                "after_min":   max(5,  min(45, int(it.get("after_min",  BLACKOUT_AFTER_MINUTES)))),
                "gold_impact": str(it.get("gold_impact", "MEDIUM")).upper(),
            }

        _GEMINI_NEWS_CACHE.update({
            "date": today_str,
            "hash": payload_sig,
            "ts": now_ts,
            "decisions": decisions,
        })
        try:
            os.makedirs(_LOG_DIR, exist_ok=True)
            with open(_GEMINI_DISK_CACHE, "w", encoding="utf-8") as f:
                json.dump(_GEMINI_NEWS_CACHE, f)
        except Exception:
            pass
        logger.info(f"🔮 Gemini classified {len(decisions)} Forex Factory events for {today_str} IST")
        return decisions

    except Exception as e:
        logger.warning(f"⚠️ Gemini news evaluation skipped ({e}) — using deterministic Forex Factory rules")
        _GEMINI_NEWS_CACHE.update({
            "date": today_str,
            "hash": payload_sig,
            "ts": now_ts,
            "decisions": {},
        })
        return {}


def _resolve_ff_schedule_for_date(events: list[dict], now_ist: datetime) -> list[dict]:
    """Combines Forex Factory events for today's IST date (plus near-midnight neighbors) with Gemini decisions."""
    today_str = now_ist.strftime("%Y-%m-%d")
    relevant = [
        ev for ev in events
        if abs((ev["dt_ist"].date() - now_ist.date()).days) <= 1
    ]
    today_only = [ev for ev in relevant if ev["dt_ist"].date() == now_ist.date()]
    gemini_map = _classify_today_with_gemini(today_only, today_str)

    resolved = []
    for ev in relevant:
        g = gemini_map.get(ev["title"], {})
        is_ff_high = ev["impact"].lower() == "high"
        # Safety floor: FF High impact USD/ALL events are ALWAYS blocked even if Gemini fails/disagrees
        should_block = is_ff_high or g.get("block", _is_default_gold_event(ev))
        if not should_block:
            continue

        before_min = g.get("before_min", BLACKOUT_BEFORE_MINUTES)
        after_min  = g.get("after_min",  BLACKOUT_AFTER_MINUTES)
        impact_lbl = g.get("gold_impact", ev["impact"].upper())
        source_lbl = "forex_factory+gemini" if ev["title"] in gemini_map else "forex_factory"

        resolved.append({
            "title":      ev["title"],
            "dt_ist":     ev["dt_ist"],
            "impact":     impact_lbl,
            "before_min": before_min,
            "after_min":  after_min,
            "source":     source_lbl,
        })
    return resolved


# ─────────────────────────────────────────────────────────────
#  Layer 3: Hardcoded Schedule Fallback
# ─────────────────────────────────────────────────────────────
def _week_of_month(dt: datetime) -> int:
    count = 0
    for d in range(1, dt.day + 1):
        if dt.replace(day=d).weekday() == dt.weekday():
            count += 1
    return count


def _is_last_occurrence(dt: datetime) -> bool:
    import calendar
    _, last_day = calendar.monthrange(dt.year, dt.month)
    for d in range(dt.day + 1, last_day + 1):
        if dt.replace(day=d).weekday() == dt.weekday():
            return False
    return True


def _event_time_ist(event: dict, now_ist: datetime) -> datetime | None:
    if DAY_MAP.get(event['day'], -1) != now_ist.weekday():
        return None
    week = event['week']
    if week == 'every':
        pass
    elif week == -1:
        if not _is_last_occurrence(now_ist):
            return None
    elif _week_of_month(now_ist) != week:
        return None

    ev_hour = event['hour_ist']
    ev_min  = event['minute_ist']
    if now_ist.month in (11, 12, 1, 2):
        ev_total_mins = ev_hour * 60 + ev_min + 30
        ev_hour = (ev_total_mins // 60) % 24
        ev_min  = ev_total_mins % 60

    return now_ist.replace(hour=ev_hour, minute=ev_min, second=0, microsecond=0)


def _check_hardcoded(now_ist: datetime) -> dict | None:
    for event in HARDCODED_NEWS:
        news_time = _event_time_ist(event, now_ist)
        if news_time is None:
            continue

        blackout_start = news_time - timedelta(minutes=BLACKOUT_BEFORE_MINUTES)
        blackout_end   = news_time + timedelta(minutes=BLACKOUT_AFTER_MINUTES)

        if blackout_start <= now_ist <= blackout_end:
            mins_to_news = int((news_time - now_ist).total_seconds() / 60)
            return {
                'event'        : event['name'],
                'impact'       : event['impact'],
                'news_time_ist': news_time.strftime('%H:%M'),
                'mins_to_news' : max(0, mins_to_news),
                'source'       : 'hardcoded_fallback',
            }
    return None


# ─────────────────────────────────────────────────────────────
#  MAIN FUNCTIONS: is_news_blackout() & get_next_news_event()
# ─────────────────────────────────────────────────────────────
def is_news_blackout(now_ist: datetime | None = None) -> dict | None:
    """
    Checks if a Gold-impacting news blackout window is currently active.
    Uses Forex Factory live feed + Gemini AI classification, falling back to hardcoded schedule.
    """
    if now_ist is None:
        now_ist = datetime.now(IST)
    elif now_ist.tzinfo is None:
        now_ist = IST.localize(now_ist)
    else:
        now_ist = now_ist.astimezone(IST)

    ff_events = _fetch_forex_factory_events()
    if ff_events is not None:
        scheduled = _resolve_ff_schedule_for_date(ff_events, now_ist)
        for ev in scheduled:
            start_dt = ev["dt_ist"] - timedelta(minutes=ev["before_min"])
            end_dt   = ev["dt_ist"] + timedelta(minutes=ev["after_min"])
            if start_dt <= now_ist <= end_dt:
                mins_to_news = int((ev["dt_ist"] - now_ist).total_seconds() / 60)
                return {
                    'event'        : ev["title"],
                    'impact'       : ev["impact"],
                    'news_time_ist': ev["dt_ist"].strftime('%H:%M'),
                    'mins_to_news' : max(0, mins_to_news),
                    'source'       : ev["source"],
                }
        return None

    return _check_hardcoded(now_ist)


def get_next_news_event(now_ist: datetime | None = None) -> dict | None:
    """
    Returns today's next upcoming Gold-impacting news event (IST).
    """
    if now_ist is None:
        now_ist = datetime.now(IST)
    elif now_ist.tzinfo is None:
        now_ist = IST.localize(now_ist)
    else:
        now_ist = now_ist.astimezone(IST)

    upcoming = []
    ff_events = _fetch_forex_factory_events()
    if ff_events is not None:
        for ev in _resolve_ff_schedule_for_date(ff_events, now_ist):
            if ev["dt_ist"] > now_ist and ev["dt_ist"].date() == now_ist.date():
                mins = int((ev["dt_ist"] - now_ist).total_seconds() / 60)
                upcoming.append({
                    'event'        : ev["title"],
                    'impact'       : ev["impact"],
                    'news_time_ist': ev["dt_ist"].strftime('%H:%M'),
                    'mins_away'    : mins,
                    'source'       : ev["source"],
                })
        if upcoming:
            return min(upcoming, key=lambda x: x['mins_away'])
        return None

    for event in HARDCODED_NEWS:
        news_time = _event_time_ist(event, now_ist)
        if news_time is None:
            continue
        if news_time > now_ist:
            mins = int((news_time - now_ist).total_seconds() / 60)
            upcoming.append({
                'event'        : event['name'],
                'impact'       : event['impact'],
                'news_time_ist': news_time.strftime('%H:%M'),
                'mins_away'    : mins,
                'source'       : 'hardcoded_fallback',
            })

    if upcoming:
        return min(upcoming, key=lambda x: x['mins_away'])
    return None


# ─────────────────────────────────────────────────────────────
#  Quick Test
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    logging.basicConfig(level=logging.INFO)

    result = is_news_blackout()
    if result:
        print(f"\n🚨 BLACKOUT ACTIVE!")
        print(f"   Event  : {result['event']}")
        print(f"   Impact : {result['impact']}")
        print(f"   Time   : {result['news_time_ist']} IST")
        print(f"   In     : {result['mins_to_news']} minutes")
        print(f"   Source : {result['source']}")
    else:
        print("\n✅ No blackout — trading allowed")
        nxt = get_next_news_event()
        if nxt:
            print(f"   Next event: {nxt['event']} @ {nxt['news_time_ist']} IST ({nxt['mins_away']} min away) [{nxt['source']}]")
