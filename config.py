# ============================================================
#   AI Gold Empire ("Mega City") - Configuration
#   100-Model Hierarchical AI Trading Architecture (XAUUSDm M1)
# ============================================================

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

for _d in (MODELS_DIR, DATA_DIR, LOGS_DIR):
    os.makedirs(_d, exist_ok=True)

# --- MT5 Settings (Switchable Trial / Real via env vars or direct edit) ---
MT5_MODE = os.getenv("EMPIRE_MT5_MODE", "TRIAL").upper().strip()  # "TRIAL" or "REAL"
MT5_LOGIN = int(os.getenv("EMPIRE_MT5_LOGIN", "0"))
MT5_PASSWORD = os.getenv("EMPIRE_MT5_PASSWORD", "")
MT5_SERVER = os.getenv(
    "EMPIRE_MT5_SERVER",
    "Exness-MT5Real17" if MT5_MODE == "REAL" else "Exness-MT5Trial17",
)
MT5_PATH = os.getenv("EMPIRE_MT5_PATH", r"C:\Program Files\MetaTrader 5\terminal64.exe")

# --- Trading Settings ---
SYMBOL = "XAUUSDm"
TIMEFRAME = "M1"
MAGIC_NUMBER = 20261217  # Unique AI Gold Empire ID (isolated from GOLD BOT HYBRID)

# --- Risk Management (Calibrated for ~$100 Account & Low-DD Growth) ---
RISK_PERCENT = 2.0
MIN_LOT = 0.01
MAX_LOT = 1.0
ATR_SL_MULT = 3.5          # SL = M1 ATR * 3.5
ATR_TP_MULT = 7.0          # TP = M1 ATR * 7.0 (1:2.0 R:R)
MAX_OPEN_TRADES = 1
MAX_SL_POINTS = 15.0       # Hard cap: max $15 loss per 0.01 lot
MIN_ATR_POINTS = 1.7       # Skip dead/choppy market
MAX_SPREAD_POINTS = 0.70   # Max live spread ($0.70 = 700 Exness pts)
MAX_DAILY_LOSS = 20.0      # IST daily circuit breaker ($20)
POST_SL_COOLDOWN_MINUTES = 40
MAX_HOLD_SECONDS = 14400   # 4H timeout for non-runner trades

# --- Runner Mode (Remove TP & Trail Profit Beyond Target) ---
RUNNER_TRIGGER_PCT = 0.88    # Remove TP at 88% of target & start trailing
RUNNER_SL_FLOOR_PCT = 0.80   # Lock 80% of target immediately on activation
RUNNER_TRAIL_GAP_PCT = 0.13  # Trail SL 13% behind peak price

# --- AI Model & Hierarchy Settings ---
EMPIRE_BUNDLE_PATH = os.path.join(MODELS_DIR, "empire_bundle.pkl")
EMPIRE_SCORECARD_PATH = os.path.join(MODELS_DIR, "empire_scorecard.csv")
EMPIRE_CACHE_PATH = os.path.join(DATA_DIR, "empire_mtf_cache.pkl")
EMPIRE_LOOKBACK_M1 = 3000

# Executive thresholds (symmetric balanced boss_ceo centered at 0.50;
# 0.58 corresponds to Phase-A B4 unseen OOF 75th percentile = 0.5791)
BOSS_CONF_MIN = 0.58         # Minimum Boss CEO balanced win probability (top ~25% conviction)
ALPHA_EDGE_MIN = 0.0         # Optional minimum |dir_alpha - 0.50| edge (0.0 lets symmetric Boss decide)
DEFENSE_SURVIVAL_MIN = 0.45  # Minimum dir_defense survival score (veto early-SL/chop traps)
PORTFOLIO_HIGH_CONV = 0.60   # Lot-scaling threshold from dir_portfolio + Boss
MIN_HEAD_AGREEMENT = 0.667   # Require at least 4 of 6 directional heads to agree
CHOP_ADX_MAX = 14.0          # Avoid low-trend-strength entries
CHOP_KER_MAX = 0.18          # Avoid noisy/mean-reverting entries
POINT_VALUE_GOLD = 0.001     # Exness XAUUSDm 3-digit point -> price multiplier

# --- Macro & Session Filters ---
HTF_FILTER_ENABLED = True
SESSION_FILTER_ENABLED = True
ALLOWED_START_HOUR_IST = 15
ALLOWED_END_HOUR_IST = 23

# --- SM Levels v6 Structural Guard (AUTO = SHIELD -> SNIPER @ 25% DD) ---
HYBRID_MODE = "AUTO"         # "AUTO", "SHIELD", "SNIPER"
HYBRID_DD_SWITCH_PCT = 25.0
HYBRID_STRICT_TREND = True
HYBRID_WALL_MIN_ATR = 0.35
SM_BARS_M15 = 1200
SM_BARS_M30 = 700
SM_BARS_H1 = 500
SM_BARS_H4 = 300
SM_BARS_D1 = 250

# --- Training / Benchmark Date Windows ---
WARMUP_START_DATE = "2025-07-10"
TRAIN_START_DATE = "2025-07-22"
TRAIN_END_DATE = "2026-05-05"
OOS_START_DATE = "2026-05-06"
OOS_END_DATE = "2026-12-17"
PURGE_GAP_BARS = 240         # 4H purge gap between chronological walk-forward blocks

# --- Advisory LLM (Gemini News & Trade Journal) ---
LLM_PROVIDER = os.getenv("EMPIRE_LLM_PROVIDER", "none")  # "gemini" or "none"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
NEWS_FILTER_ENABLED = True

# --- Telegram Alerts ---
TELEGRAM_ENABLED = bool(os.getenv("TELEGRAM_BOT_TOKEN", ""))
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# --- Logging ---
LOG_FILE = os.path.join(LOGS_DIR, "empire_bot.log")
TRADE_LOG_CSV = os.path.join(LOGS_DIR, "empire_live_trades.csv")
