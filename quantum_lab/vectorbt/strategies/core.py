"""
Core strategy signal logic — ported to vectorbt for high-speed sweep.

Non-colinear indicator set:
  1. StochRSI → momentum / exhaustion
  2. CVD      → order-flow divergence
  3. ATR      → dynamic trailing stop + breakeven

All operations are vectorized (numpy/pandas). No loops.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import talib


def compute_indicators(
    ohlcv: pd.DataFrame,
    *,
    stochrsi_k: int = 7,
    stochrsi_d: int = 3,
    stochrsi_oversold: int = 20,
    stochrsi_overbought: int = 80,
    cvd_delta_period: int = 10,
    cvd_threshold: float = 0.20,
    atr_period: int = 14,
) -> pd.DataFrame:
    """
    Compute all strategy indicators on *ohlcv* (columns: Open, High, Low, Close, Volume).
    Returns a DataFrame with original cols + computed indicators.
    """
    df = ohlcv.copy()
    close, high, low, volume = df["Close"], df["High"], df["Low"], df["Volume"]

    # ── 1. CVD (Cumulative Volume Delta) ─────────────────────────────────
    cvd_raw = (close - df["Open"]) * volume
    cvd = cvd_raw.cumsum()
    cvd_delta = cvd.diff(cvd_delta_period)
    cvd_delta_abs = cvd_delta.abs()

    # ── 2. Stochastic RSI ────────────────────────────────────────────────
    rsi = talib.RSI(close, timeperiod=stochrsi_k)
    rsi_min = rsi.rolling(stochrsi_k).min()
    rsi_max = rsi.rolling(stochrsi_k).max()
    stoch = (rsi - rsi_min) / (rsi_max - rsi_min).replace(0, np.nan) * 100
    stochrsi_k_line = stoch.rolling(stochrsi_d).mean()

    # Slow StochRSI (trend filter)
    rsi_slow = talib.RSI(close, timeperiod=21)
    rsi_slow_min = rsi_slow.rolling(21).min()
    rsi_slow_max = rsi_slow.rolling(21).max()
    stoch_slow = (rsi_slow - rsi_slow_min) / (rsi_slow_max - rsi_slow_min).replace(0, np.nan) * 100
    stochrsi_slow = stoch_slow.rolling(3).mean()

    # ── 3. ATR ───────────────────────────────────────────────────────────
    atr = talib.ATR(high, low, close, timeperiod=atr_period)

    # ── 4. Regime (trend vs range) via CVD delta ────────────────────────
    regime_trend = (cvd_delta_abs > cvd_threshold).astype(int)

    # ── 5. CVD-close divergences ────────────────────────────────────────
    fast = max(cvd_delta_period // 2, 2)
    cvd_div_pos = ((close.diff(fast) < 0) & (cvd.diff(fast) > 0)).astype(int)
    cvd_div_neg = ((close.diff(fast) > 0) & (cvd.diff(fast) < 0)).astype(int)

    # ── 6. EMA50 direction (macro filter) ───────────────────────────────
    ema50 = talib.EMA(close, timeperiod=50)
    ema50_direction = (close > ema50).astype(int)

    # ── 7. Distance-to-mean filter ──────────────────────────────────────
    ema20 = talib.EMA(close, timeperiod=20)
    dist_to_mean = (close - ema20).abs() / atr.replace(0, np.nan)
    dist_mean_filter = (dist_to_mean <= 1.5).astype(int)

    # ── 8. Volatility shield ────────────────────────────────────────────
    atr_ma = atr.rolling(20).mean()
    atr_ratio = atr / atr_ma.replace(0, np.nan)
    volatility_shield = (atr_ratio < 1.5).astype(int)

    # ── 9. Volume cascade shield ────────────────────────────────────────
    vol_sma20 = volume.rolling(20).mean()
    vol_ratio = volume / vol_sma20.replace(0, np.nan)
    vol_cascade_shield = (vol_ratio <= 3.0).astype(int)

    # ── Assemble output ─────────────────────────────────────────────────
    df["cvd"] = cvd
    df["cvd_delta"] = cvd_delta
    df["cvd_delta_abs"] = cvd_delta_abs
    df["stochrsi_k"] = stochrsi_k_line
    df["stochrsi_slow"] = stochrsi_slow
    df["atr"] = atr
    df["atr_ratio"] = atr_ratio
    df["regime_trend"] = regime_trend
    df["cvd_div_pos"] = cvd_div_pos
    df["cvd_div_neg"] = cvd_div_neg
    df["ema50_direction"] = ema50_direction
    df["dist_mean_filter"] = dist_mean_filter
    df["volatility_shield"] = volatility_shield
    df["vol_cascade_shield"] = vol_cascade_shield

    return df


def generate_entries(
    df: pd.DataFrame,
    *,
    stochrsi_oversold: int = 20,
    stochrsi_overbought: int = 80,
) -> pd.DataFrame:
    """
    Generate LONG / SHORT entry signals from pre-computed indicators.
    Returns df with added columns enter_long, enter_short.
    """
    df = df.copy()

    # Trend regime entries
    trend_mask = df["regime_trend"] == 1

    # Long: StochRSI crosses above oversold + CVD > 0 + slow > 50 + EMA50 UP
    entry_long_trend = (
        trend_mask
        & (df["stochrsi_k"].shift(1) <= stochrsi_oversold)
        & (df["stochrsi_k"] > stochrsi_oversold)
        & (df["cvd_delta"] > 0)
        & (df["stochrsi_slow"] > 50)
        & (df["volatility_shield"] == 1)
        & (df["ema50_direction"] == 1)
        & (df["dist_mean_filter"] == 1)
        & (df["vol_cascade_shield"] == 1)
    )

    # Short: StochRSI crosses below overbought + CVD < 0 + slow < 50 + EMA50 DOWN
    entry_short_trend = (
        trend_mask
        & (df["stochrsi_k"].shift(1) >= stochrsi_overbought)
        & (df["stochrsi_k"] < stochrsi_overbought)
        & (df["cvd_delta"] < 0)
        & (df["stochrsi_slow"] < 50)
        & (df["volatility_shield"] == 1)
        & (df["ema50_direction"] == 0)
        & (df["dist_mean_filter"] == 1)
        & (df["vol_cascade_shield"] == 1)
    )

    # Range regime entries
    range_mask = df["regime_trend"] == 0

    entry_long_range = (
        range_mask
        & (df["stochrsi_k"].shift(1) <= stochrsi_oversold)
        & (df["stochrsi_k"] > stochrsi_oversold)
        & (df["stochrsi_slow"] > 50)
        & (df["volatility_shield"] == 1)
        & (df["ema50_direction"] == 1)
        & (df["dist_mean_filter"] == 1)
        & (df["vol_cascade_shield"] == 1)
    )

    entry_short_range = (
        range_mask
        & (df["stochrsi_k"].shift(1) >= stochrsi_overbought)
        & (df["stochrsi_k"] < stochrsi_overbought)
        & (df["stochrsi_slow"] < 50)
        & (df["volatility_shield"] == 1)
        & (df["ema50_direction"] == 0)
        & (df["dist_mean_filter"] == 1)
        & (df["vol_cascade_shield"] == 1)
    )

    df["enter_long"] = (entry_long_trend | entry_long_range).astype(int)
    df["enter_short"] = (entry_short_trend | entry_short_range).astype(int)

    return df


def simulate_trades_vectorized(
    close: np.ndarray,
    entries_long: np.ndarray,
    entries_short: np.ndarray,
    atr: np.ndarray,
    *,
    atr_stop_mult: float = 2.5,
    atr_tp_mult: float = 4.0,
    atr_trail_offset: float = 2.0,
    max_candles: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized trade simulation con ATR stop loss, take-profit,
    breakeven hard-lock y time-exit.

    Parameters
    ----------
    close : np.ndarray
        Precios de cierre.
    entries_long, entries_short : np.ndarray
        Arrays binarios de seniales de entrada.
    atr : np.ndarray
        Valores de ATR por vela.
    atr_stop_mult : float
        Multiplicador de ATR para el stop loss.
    atr_tp_mult : float
        Multiplicador de ATR para el take profit.
    atr_trail_offset : float
        Multiplicador de ATR para activar breakeven.
    max_candles : int
        Maximo velas antes de time-exit forzado.

    Returns
    -------
    (profits, durations, exit_reasons, entry_prices) : tuple
        Arrays paralelos, uno por trade ejecutado.
    """
    # Find entry indices
    long_idx = np.where(entries_long == 1)[0]
    short_idx = np.where(entries_short == 1)[0]

    n_long = len(long_idx)
    n_short = len(short_idx)
    n = n_long + n_short

    if n == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    profits = np.zeros(n)
    durations = np.zeros(n, dtype=int)
    reasons = np.full(n, "time_exit", dtype=object)
    prices = np.zeros(n)

    # --- LONG trades ---
    for i, idx in enumerate(long_idx):
        entry_price = close[idx]
        atr_val = atr[idx]
        prices[i] = entry_price

        stop_dist = atr_val * atr_stop_mult
        tp_dist = atr_val * atr_tp_mult
        trail_dist = atr_val * atr_trail_offset

        stop_price = entry_price - stop_dist
        tp_price = entry_price + tp_dist
        trail_price = entry_price + trail_dist

        end = min(idx + max_candles + 1, len(close))
        future = close[idx:end]

        # Track breakeven: once trail_price is hit, stop moves to entry
        be_activated = False
        hit_stop = len(future)
        hit_tp = len(future)
        hit_be = len(future)

        for j in range(1, len(future)):
            if not be_activated and future[j] >= trail_price:
                be_activated = True
                stop_price = entry_price  # breakeven
                hit_be = j

            if future[j] <= stop_price:
                hit_stop = j
                reasons[i] = "stop_loss"
                break

            if future[j] >= tp_price:
                hit_tp = j
                reasons[i] = "take_profit"
                break

        exit_j = min(hit_stop, hit_tp, len(future) - 1)
        exit_price = future[exit_j]
        profits[i] = (exit_price - entry_price) / entry_price
        durations[i] = exit_j

    # --- SHORT trades ---
    for i, idx in enumerate(short_idx):
        entry_price = close[idx]
        atr_val = atr[idx]
        prices[n_long + i] = entry_price

        stop_dist = atr_val * atr_stop_mult
        tp_dist = atr_val * atr_tp_mult
        trail_dist = atr_val * atr_trail_offset

        # Short: stop is ABOVE entry, TP is BELOW
        stop_price = entry_price + stop_dist
        tp_price = entry_price - tp_dist
        trail_price = entry_price - trail_dist

        end = min(idx + max_candles + 1, len(close))
        future = close[idx:end]

        be_activated = False
        hit_stop = len(future)
        hit_tp = len(future)

        for j in range(1, len(future)):
            if not be_activated and future[j] <= trail_price:
                be_activated = True
                stop_price = entry_price
                hit_be = j

            if future[j] >= stop_price:
                hit_stop = j
                reasons[n_long + i] = "stop_loss"
                break

            if future[j] <= tp_price:
                hit_tp = j
                reasons[n_long + i] = "take_profit"
                break

        exit_j = min(hit_stop, hit_tp, len(future) - 1)
        exit_price = future[exit_j]
        profits[n_long + i] = (entry_price - exit_price) / entry_price
        durations[n_long + i] = exit_j

    return profits, durations, reasons, prices
