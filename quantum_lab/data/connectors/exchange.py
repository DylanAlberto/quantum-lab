"""Multi-exchange data connector (Binance, Bitget, Bybit, OKX)."""
from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Literal
from abc import ABC, abstractmethod


class ExchangeConnector(ABC):
    """Abstract base for exchange data connectors."""

    def __init__(self, exchange: str):
        self.exchange = exchange

    @abstractmethod
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "15m",
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        ...

    @abstractmethod
    def fetch_open_interest(
        self, symbol: str, timeframe: str = "15m"
    ) -> pd.Series:
        ...

    @abstractmethod
    def fetch_funding_rate(
        self, symbol: str, timeframe: str = "1h"
    ) -> pd.Series:
        ...


class BinanceFutures(ExchangeConnector):
    """Binance USDⓈ-M Futures data via public REST."""

    def __init__(self):
        super().__init__("binance")

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "15m",
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        # Uses ccxt or direct binance API
        # Returns columns: date, open, high, low, close, volume
        from pathlib import Path

        # Delegate to local feather cache if available
        data_dir = (
            Path(__file__).resolve().parent.parent.parent.parent.parent
            / "freqtrade-adaptive-bot"
            / "user_data"
            / "data"
            / "binance"
            / "futures"
        )
        pair_file = data_dir / f"{symbol.replace('/', '_').replace(':', '_')}-{timeframe}-futures.feather"
        if pair_file.exists():
            df = pd.read_feather(pair_file)
            df["date"] = pd.to_datetime(df["date"])
            df.set_index("date", inplace=True)
            return df

        raise FileNotFoundError(
            f"No cached data for {symbol} {timeframe}. "
            f"Run `freqtrade download-data` first."
        )

    def fetch_open_interest(
        self, symbol: str, timeframe: str = "15m"
    ) -> pd.Series:
        # Placeholder — requires Binance API key
        return pd.Series(dtype=float)

    def fetch_funding_rate(
        self, symbol: str, timeframe: str = "1h"
    ) -> pd.Series:
        data_dir = (
            Path(__file__).resolve().parent.parent.parent.parent.parent
            / "freqtrade-adaptive-bot"
            / "user_data"
            / "data"
            / "binance"
            / "futures"
        )
        pair_file = data_dir / f"{symbol.replace('/', '_').replace(':', '_')}-{timeframe}-funding_rate.feather"
        if pair_file.exists():
            df = pd.read_feather(pair_file)
            df["date"] = pd.to_datetime(df["date"])
            return df.set_index("date")["open"]
        return pd.Series(dtype=float)


class BitgetFutures(ExchangeConnector):
    """Bitget futures data connector."""

    def __init__(self):
        super().__init__("bitget")

    def fetch_ohlcv(self, symbol, timeframe="15m", start=None, end=None):
        # TODO: implement Bitget REST API
        raise NotImplementedError("Bitget connector pending API setup")

    def fetch_open_interest(self, symbol, timeframe="15m"):
        raise NotImplementedError

    def fetch_funding_rate(self, symbol, timeframe="1h"):
        raise NotImplementedError


def get_connector(exchange: Literal["binance", "bitget"]) -> ExchangeConnector:
    """Factory: return the correct connector for *exchange*."""
    registry = {
        "binance": BinanceFutures,
        "bitget": BitgetFutures,
    }
    cls = registry.get(exchange)
    if cls is None:
        raise ValueError(f"Unsupported exchange: {exchange}")
    return cls()
