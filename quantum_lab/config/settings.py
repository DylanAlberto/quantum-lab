"""
Central configuration for quantum-lab.
All paths, exchange keys, and strategy defaults live here.
"""
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parent

# ── Data ──────────────────────────────────────────────────────────
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# ── Exchanges ──────────────────────────────────────────────────────
EXCHANGES: list[Literal["binance", "bitget", "bybit", "okx"]] = [
    "binance",
    "bitget",
]

FUTURES_PAIRS = [
    "WLD/USDT",
    "ARC/USDT",
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
]

# ── Vectorbt – heatmap sweeps ────────────────────────────────────
HEATMAP = {
    "stochrsi_k": (3, 21, 2),
    "stochrsi_d": (2, 10, 1),
    "stochrsi_oversold": (10, 40, 2),
    "stochrsi_overbought": (60, 90, 2),
    "cvd_delta_period": (3, 30, 2),
    "cvd_threshold": (0.05, 0.50, 0.02),
    "atr_period": (7, 21, 2),
    "atr_stop_mult": (1.5, 4.0, 0.25),
    "atr_trail_offset": (1.0, 3.0, 0.25),
    "max_candles": (8, 24, 2),
}

MIN_TRADES_FOR_ZONE = 30
PROFIT_FACTOR_FLOOR = 1.15
SORTINO_FLOOR = 0.5
MAX_DD = 0.05  # 5 %

# ── FreqAI ─────────────────────────────────────────────────────────
FREQAI = {
    "model": "LightGBMRegressor",  # or XGBoostRegressor
    "train_periods": 48,            # candles
    "backtest_periods": 24,
    "label_period_candles": 6,      # forward-looking label
    "shuffle_filter": True,
    "feature_parameters": {
        "periods": (6, 12, 24, 48),
        "include_cvd": True,
        "include_stochrsi": True,
        "include_oi": True,
        "include_funding_rate": True,
    },
}

# ── Walk-Forward ────────────────────────────────────────────────────
WALKFORWARD = {
    "window_train": "60d",
    "window_test": "15d",
    "step": "15d",
    "min_anchors": 5,
}
