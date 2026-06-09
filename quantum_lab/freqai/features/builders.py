"""
Feature engineering pipeline for FreqAI models.

Construye datasets de features a partir de las zonas calientes
descubiertas por el heatmap de vectorbt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import talib


def build_features(
    ohlcv: pd.DataFrame,
    *,
    periods: tuple[int, ...] = (6, 12, 24, 48),
    include_cvd: bool = True,
    include_stochrsi: bool = True,
    include_oi: bool = False,
    include_funding_rate: bool = False,
) -> pd.DataFrame:
    """
    Generate feature matrix for FreqAI training.

    Each original column (close, volume, etc.) is expanded into
    multiple lag/returns/rolling features.

    Returns a DataFrame with columns named for FreqAI consumption.
    """
    df = ohlcv.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    features = {}

    # ── Price-derived features ──────────────────────────────────────
    for p in periods:
        features[f"ret_{p}"] = close.pct_change(p)
        features[f"volatility_{p}"] = close.pct_change().rolling(p).std()
        features[f"volume_ratio_{p}"] = volume / volume.rolling(p).mean()

    # ── TA-Lib indicators ───────────────────────────────────────────
    for p in periods:
        rsi = talib.RSI(close, timeperiod=p)
        features[f"rsi_{p}"] = rsi

    features["atr_14"] = talib.ATR(high, low, close, timeperiod=14)
    features["ema_20"] = talib.EMA(close, timeperiod=20)
    features["ema_50"] = talib.EMA(close, timeperiod=50)
    features["bb_upper"], features["bb_mid"], features["bb_lower"] = (
        talib.BBANDS(close, timeperiod=20, nbdevup=2, nbdevdn=2)
    )
    features["distance_bb"] = (close - features["bb_mid"]) / (
        features["bb_upper"] - features["bb_lower"]
    )

    macd, macd_signal, macd_hist = talib.MACD(close)
    features["macd"] = macd
    features["macd_signal"] = macd_signal
    features["macd_hist"] = macd_hist

    # ── CVD order-flow ──────────────────────────────────────────────
    if include_cvd:
        cvd_raw = (close - df["Open"]) * volume
        features["cvd"] = cvd_raw.cumsum()
        for p in periods:
            features[f"cvd_delta_{p}"] = features["cvd"].diff(p)
            features[f"cvd_div_{p}"] = (
                (close.diff(p // 2) > 0) & (features["cvd"].diff(p // 2) < 0)
            ).astype(int)

    # ── StochRSI ────────────────────────────────────────────────────
    if include_stochrsi:
        rsi_fast = talib.RSI(close, timeperiod=7)
        rsi_min = rsi_fast.rolling(7).min()
        rsi_max = rsi_fast.rolling(7).max()
        stoch = (rsi_fast - rsi_min) / (rsi_max - rsi_min).replace(0, np.nan)
        features["stochrsi_k"] = stoch.rolling(3).mean() * 100
        features["stochrsi_d"] = (
            features["stochrsi_k"].rolling(3).mean()
        )

    # ── OI / Funding (placeholder) ──────────────────────────────────
    if include_oi:
        features["oi_change"] = 0.0  # placeholder
    if include_funding_rate:
        features["funding_rate"] = 0.0  # placeholder

    result = pd.DataFrame(features, index=df.index)
    result = result.replace([np.inf, -np.inf], np.nan)

    return result


def build_labels(
    ohlcv: pd.DataFrame,
    horizon: int = 6,
) -> pd.Series:
    """
    Generate forward-looking label for supervised learning.

    Label = future return over *horizon* candles.
    Used by FreqAI as the target variable.
    """
    future_ret = ohlcv["Close"].pct_change(horizon).shift(-horizon)
    return future_ret.rename("label")


def prepare_dataset(
    ohlcv: pd.DataFrame,
    feature_config: dict | None = None,
    label_horizon: int = 6,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build complete feature matrix + label vector.
    Alignment: both returned as (n_samples, n_features) and (n_samples,).
    """
    if feature_config is None:
        from quantum_lab.config.settings import FREQAI
        feature_config = FREQAI["feature_parameters"]

    features = build_features(ohlcv, **feature_config)
    labels = build_labels(ohlcv, horizon=label_horizon)

    # Align: drop rows where features or labels are NaN
    aligned = features.join(labels, how="inner").dropna()
    return aligned.drop(columns=["label"]), aligned["label"]
