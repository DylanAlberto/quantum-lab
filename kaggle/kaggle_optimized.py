#!/usr/bin/env python3
"""
quantum-lab :: KAGGLE OPTIMIZED PIPELINE
=========================================
Pipeline completo optimizado para Kaggle (Linux, multi-core, GPU).

Ventajas sobre ejecución local:
  - 4-8 CPU cores con joblib Parallel REAL (sin Windows locks)
  - GPU P100/T4 para LightGBM/XGBoost (40-100x más rápido)
  - 16-32GB RAM para grids grandes
  - 20h de runtime continuo
  - Resultados exportables como CSV

Arquitectura paralela:
  main()
   ├── stage 1: heatmap_sweep()      ← joblib Parallel(n_jobs=-1)
   ├── stage 2: extract_hot_zones()
   ├── stage 3: train_models()        ← LightGBM GPU
   ├── stage 4: walk_forward()        ← joblib Parallel(n_jobs=-1)
   └── stage 5: export_results()

Uso en Kaggle:
  1. Sube datos OHLCV como Dataset Kaggle (feather o parquet)
  2. Crea notebook + añade Dataset como input
  3. Ejecuta este script como celda principal
  4. Descarga CSV de resultados desde /kaggle/working/

Autor: Tradia | Proyecto: quantum-lab
"""
from __future__ import annotations

import gc
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Kaggle detection ───────────────────────────────────────────────
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
if ON_KAGGLE:
    print("[kaggle] Running on Kaggle — multi-core + GPU disponible")
    DATA_DIR = Path("/kaggle/input/wld-futures-data")
    OUT_DIR = Path("/kaggle/working")
else:
    print("[kaggle] Running locally (test mode)")
    DATA_DIR = Path(__file__).resolve().parent.parent / "freqtrade-adaptive-bot" / "user_data" / "data" / "binance" / "futures"
    OUT_DIR = Path(__file__).resolve().parent.parent / "quantum-lab" / "vectorbt" / "heatmaps"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Configuration ──────────────────────────────────────────────────
N_JOBS = os.cpu_count() or 4
print(f"[kaggle] CPU cores: {N_JOBS}")

# Grid de parámetros reducido para cubrir el espacio óptimo
# Enfocado en: Oversold, Overbought, CVD threshold, ATR stop, Trail offset
GRID_CONFIG = {
    "stochrsi_oversold": (8, 35, 3),       # 10 valores
    "stochrsi_overbought": (70, 90, 2),     # 11 valores
    "cvd_threshold": (0.05, 0.50, 0.05),   # 10 valores
    "atr_stop_mult": (1.5, 4.0, 0.5),      # 6 valores
    "atr_trail_offset": (1.0, 3.0, 0.5),   # 5 valores
}
# Grid total: 10 x 11 x 10 x 6 x 5 = 33,000 combos aprox

# Parámetros fijos (baseline V24)
FIXED_PARAMS = {
    "stochrsi_k": 7,
    "stochrsi_d": 3,
    "cvd_delta_period": 10,
    "atr_period": 14,
    "atr_tp_mult": 4.0,
    "max_candles": 16,
}

# Mínimos para filtrar ruido
MIN_TRADES = 20
PF_FLOOR = 1.0


# ═══════════════════════════════════════════════════════════════════
# 1. DATA LOADER + DOWNLOADER (autónomo, con caché)
# ═══════════════════════════════════════════════════════════════════

def make_pair_file(pair: str) -> str:
    """Convierte WLD_USDT_USDT o WLD/USDT:USDT a nombre de archivo."""
    return pair.replace("/", "_").replace(":", "_")


def make_pair_ccxt(pair: str) -> str:
    """Convierte a formato ccxt: WLD_USDT_USDT -> WLD/USDT:USDT"""
    parts = pair.split("_")
    if len(parts) == 3:
        return f"{parts[0]}/{parts[1]}:{parts[2]}"
    if "/" in pair:
        return pair
    return pair


def download_from_binance(
    pair: str,
    timeframe: str = "15m",
    limit: int = 20000,
    cache_dir: str | None = None,
) -> pd.DataFrame:
    """
    Descarga OHLCV desde API pública de Binance (sin API key).
    Hace caché en cache_dir para no re-descargar.
    """
    import requests
    import time as _time

    pair_ccxt = make_pair_ccxt(pair)
    pair_file = make_pair_file(pair)

    # Caché
    if cache_dir:
        cache_path = Path(cache_dir) / f"{pair_file}-{timeframe}.feather"
        if cache_path.exists():
            df = pd.read_feather(cache_path)
            df.columns = [c.capitalize() for c in df.columns]
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])
                df = df.set_index("Date")
            elif "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            print(f"[data] Cache HIT: {cache_path.name} ({len(df)} candles)")
            return df

    # Construir el símbolo para Binance API: WLDUSDT
    symbol_spot = pair_ccxt.replace("/", "").split(":")[0]
    interval_map = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d"}
    interval = interval_map.get(timeframe, timeframe)

    all_candles = []
    end_time = None
    remaining = limit

    print(f"[data] Downloading {pair_file} {timeframe} from Binance API...")

    while remaining > 0:
        batch = min(remaining, 1000)
        url = f"https://api.binance.com/api/v3/klines"
        params = {
            "symbol": symbol_spot,
            "interval": interval,
            "limit": batch,
        }
        if end_time:
            params["endTime"] = end_time

        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            candles = resp.json()
        except Exception as e:
            print(f"[data] Binance API error: {e}")
            print(f"[data] Trying USDT-perpetual futures endpoint...")
            # Fallback: usar endpoint de futures
            url2 = f"https://fapi.binance.com/fapi/v1/klines"
            params2 = {
                "symbol": symbol_spot + "USDT",
                "interval": interval,
                "limit": batch,
            }
            # Quitar USDT duplicado si ya está
            if symbol_spot.endswith("USDT"):
                params2["symbol"] = symbol_spot
            else:
                params2["symbol"] = symbol_spot + "USDT"
            if end_time:
                params2["endTime"] = end_time
            try:
                resp2 = requests.get(url2, params=params2, timeout=30)
                resp2.raise_for_status()
                candles = resp2.json()
            except Exception as e2:
                print(f"[data] Futures API also failed: {e2}")
                break

        if not candles or len(candles) == 0:
            break

        for c in candles:
            all_candles.append({
                "date": pd.Timestamp.fromtimestamp(c[0] / 1000, tz="UTC"),
                "open": float(c[1]),
                "high": float(c[2]),
                "low": float(c[3]),
                "close": float(c[4]),
                "volume": float(c[5]),
            })

        end_time = candles[0][0]  # para siguiente batch, ir más atrás
        remaining -= batch

        # Respetar rate limit de Binance
        _time.sleep(0.3)

    if len(all_candles) == 0:
        raise RuntimeError(
            f"No data downloaded for {pair} {timeframe}. "
            f"Check pair name or internet connection."
        )

    df = pd.DataFrame(all_candles)
    df = df.set_index("date").sort_index()

    print(f"[data] Downloaded {len(df)} candles ({df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d})")

    # Guardar en caché
    if cache_dir:
        cache_path = Path(cache_dir) / f"{pair_file}-{timeframe}.feather"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Reset index for feather (no guarda índices datetime)
        df.to_feather(cache_path)
        print(f"[data] Cached to {cache_path}")

    return df


def load_data(
    pair: str = "WLD_USDT_USDT",
    timeframe: str = "15m",
    max_candles: int = 20000,
    cache_dir: str | None = None,
) -> pd.DataFrame:
    """
    Carga OHLCV. Estrategia:
      1. Busca feather en DATA_DIR (feathers locales / Kaggle Dataset)
      2. Busca feather en caché
      3. Descarga desde API pública de Binance
    """
    pair_file = make_pair_file(pair)

    # 1. DATA_DIR
    for ext in ["-futures.feather", ".feather", ".parquet"]:
        p = Path(DATA_DIR) / f"{pair_file}-{timeframe}{ext}"
        if p.exists():
            df = pd.read_feather(p)
            df.columns = [c.capitalize() for c in df.columns]
            if "Date" in df.columns:
                df = df.rename(columns={"Date": "date"})
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")
            print(f"[data] {pair_file} {timeframe}: {len(df)} candles (from {p.name})")
            return df

    # 2. Cache dir
    if cache_dir:
        cache_path = Path(cache_dir) / f"{pair_file}-{timeframe}.feather"
        if cache_path.exists():
            df = pd.read_feather(cache_path)
            df.columns = [c.capitalize() for c in df.columns]
            if "Date" in df.columns:
                df = df.rename(columns={"Date": "date"})
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")
            print(f"[data] {pair_file} {timeframe}: {len(df)} candles (cached)")
            return df

    # 3. Download desde Binance API pública
    print(f"[data] No local data. Downloading from Binance API...")
    df = download_from_binance(pair, timeframe, limit=max_candles, cache_dir=cache_dir)

    # Trim al max solicitado (tomar las últimas velas)
    if len(df) > max_candles:
        df = df.iloc[-max_candles:]

    return df


# ═══════════════════════════════════════════════════════════════════
# 2. CORE STRATEGY (vectorized, numpy)
# ═══════════════════════════════════════════════════════════════════

def compute_indicators(ohlcv: pd.DataFrame, **kw) -> pd.DataFrame:
    """Indicadores vectorizados. Sin TA-Lib — implementación numpy pura."""
    close = ohlcv["Close"].values.astype(np.float64)
    high = ohlcv["High"].values.astype(np.float64)
    low = ohlcv["Low"].values.astype(np.float64)
    vol = ohlcv["Volume"].values.astype(np.float64)
    n = len(close)

    sk = kw.get("stochrsi_k", 7)
    sd = kw.get("stochrsi_d", 3)
    cd = kw.get("cvd_delta_period", 10)
    cvd_t = kw.get("cvd_threshold", 0.20)
    atr_p = kw.get("atr_period", 14)

    out: dict[str, np.ndarray] = {}

    # ── RSI (numpy) ──────────────────────────────────────────────
    def _rsi(series: np.ndarray, period: int) -> np.ndarray:
        delta = np.diff(series, prepend=series[0])
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)
        avg_gain = pd.Series(gains).ewm(span=period, adjust=False).mean().values
        avg_loss = pd.Series(losses).ewm(span=period, adjust=False).mean().values
        rs = avg_gain / np.maximum(avg_loss, 1e-10)
        return 100 - (100 / (1 + rs))

    rsi = _rsi(close, sk)

    # ── StochRSI ─────────────────────────────────────────────────
    rsi_roll_min = pd.Series(rsi).rolling(sk).min().values
    rsi_roll_max = pd.Series(rsi).rolling(sk).max().values
    stoch = np.where(
        (rsi_roll_max - rsi_roll_min) > 1e-10,
        (rsi - rsi_roll_min) / (rsi_roll_max - rsi_roll_min) * 100,
        50,
    )
    stochrsi_k = pd.Series(stoch).rolling(sd).mean().values

    # ── Slow StochRSI (21, 3) ────────────────────────────────────
    rsi_slow = _rsi(close, 21)
    rsi_smin = pd.Series(rsi_slow).rolling(21).min().values
    rsi_smax = pd.Series(rsi_slow).rolling(21).max().values
    stoch_s = np.where(
        (rsi_smax - rsi_smin) > 1e-10,
        (rsi_slow - rsi_smin) / (rsi_smax - rsi_smin) * 100,
        50,
    )
    stochrsi_slow = pd.Series(stoch_s).rolling(3).mean().values

    # ── ATR ──────────────────────────────────────────────────────
    tr = np.maximum(
        high - low,
        np.maximum(
            np.abs(high - np.roll(close, 1)),
            np.abs(low - np.roll(close, 1)),
        ),
    )
    tr[0] = high[0] - low[0]
    atr = pd.Series(tr).ewm(span=atr_p, adjust=False).mean().values

    # ── CVD ───────────────────────────────────────────────────────
    cvd_raw = (close - ohlcv["Open"].values) * vol
    cvd = np.cumsum(cvd_raw)
    cvd_delta = np.diff(cvd, prepend=cvd[0])
    cvd_delta[:cd] = 0  # warmup

    # ── Regime ────────────────────────────────────────────────────
    regime = (np.abs(cvd_delta) > cvd_t).astype(np.int32)

    # ── Divergences ───────────────────────────────────────────────
    fast = max(cd // 2, 2)
    cvd_diff = np.diff(cvd, prepend=cvd[0])
    close_diff = np.diff(close, prepend=close[0])
    cvd_div_pos = ((close_diff < 0) & (cvd_diff > 0)).astype(np.int32)
    cvd_div_neg = ((close_diff > 0) & (cvd_diff < 0)).astype(np.int32)

    # ── EMA50 direction ───────────────────────────────────────────
    ema50 = pd.Series(close).ewm(span=50, adjust=False).mean().values
    ema50_dir = (close > ema50).astype(np.int32)

    # ── Volatility shield ─────────────────────────────────────────
    atr_ma = pd.Series(atr).rolling(20).mean().values
    atr_ratio = atr / np.maximum(atr_ma, 1e-10)
    vol_shield = (atr_ratio < 1.5).astype(np.int32)

    # ── Distance-to-mean filter ───────────────────────────────────
    ema20 = pd.Series(close).ewm(span=20, adjust=False).mean().values
    dist = np.abs(close - ema20) / np.maximum(atr, 1e-10)
    dist_filter = (dist <= 1.5).astype(np.int32)

    # ── Volume cascade shield ─────────────────────────────────────
    vol_sma20 = pd.Series(vol).rolling(20).mean().values
    vol_ratio = vol / np.maximum(vol_sma20, 1e-10)
    vol_cascade = (vol_ratio <= 3.0).astype(np.int32)

    out = {
        "stochrsi_k": stochrsi_k,
        "stochrsi_slow": stochrsi_slow,
        "atr": atr,
        "cvd_delta": cvd_delta,
        "regime": regime,
        "ema50_dir": ema50_dir,
        "vol_shield": vol_shield,
        "dist_filter": dist_filter,
        "vol_cascade": vol_cascade,
        "cvd_div_pos": cvd_div_pos,
        "cvd_div_neg": cvd_div_neg,
    }
    return pd.DataFrame(out, index=ohlcv.index)


def generate_entries(df: pd.DataFrame, **kw) -> np.ndarray:
    """Devuelve array (n, 2) con columnas [enter_long, enter_short]."""
    os_val = kw.get("stochrsi_oversold", 20)
    ob_val = kw.get("stochrsi_overbought", 80)

    sk = df["stochrsi_k"].values
    ss = df["stochrsi_slow"].values
    cvd = df["cvd_delta"].values
    regime = df["regime"].values
    ema = df["ema50_dir"].values
    vs = df["vol_shield"].values
    dfilt = df["dist_filter"].values
    vc = df["vol_cascade"].values

    n = len(sk)
    long_sig = np.zeros(n, dtype=np.int32)
    short_sig = np.zeros(n, dtype=np.int32)

    # crossover detection
    cross_above = (np.roll(sk, 1) <= os_val) & (sk > os_val)
    cross_below = (np.roll(sk, 1) >= ob_val) & (sk < ob_val)

    trend = regime == 1
    rng = regime == 0

    # Trend LONG
    m = trend & cross_above & (cvd > 0) & (ss > 50) & (vs == 1) & (ema == 1) & (dfilt == 1) & (vc == 1)
    long_sig[m] = 1

    # Trend SHORT
    m = trend & cross_below & (cvd < 0) & (ss < 50) & (vs == 1) & (ema == 0) & (dfilt == 1) & (vc == 1)
    short_sig[m] = 1

    # Range LONG
    m = rng & cross_above & (ss > 50) & (vs == 1) & (ema == 1) & (dfilt == 1) & (vc == 1)
    long_sig[m] = 1

    # Range SHORT
    m = rng & cross_below & (ss < 50) & (vs == 1) & (ema == 0) & (dfilt == 1) & (vc == 1)
    short_sig[m] = 1

    return np.column_stack([long_sig, short_sig])


def simulate_trades(
    close: np.ndarray,
    entries: np.ndarray,
    atr: np.ndarray,
    **kw,
) -> dict:
    """
    Simulación completa de trades con stop, TP, breakeven y time-exit.

    entries: array (n, 2) — [enter_long, enter_short]
    """
    stop_mult = kw.get("atr_stop_mult", 2.5)
    tp_mult = kw.get("atr_tp_mult", 4.0)
    trail_off = kw.get("atr_trail_offset", 2.0)
    max_c = kw.get("max_candles", 16)

    long_idx = np.where(entries[:, 0] == 1)[0]
    short_idx = np.where(entries[:, 1] == 1)[0]
    n = len(long_idx) + len(short_idx)
    if n == 0:
        return {"profits": np.array([]), "n": 0, "reasons": np.array([])}

    profits = np.zeros(n)
    reasons = np.full(n, "time_exit", dtype=object)

    # LONG
    for i, idx in enumerate(long_idx):
        ep = close[idx]
        av = atr[idx]
        stop = ep - av * stop_mult
        tp = ep + av * tp_mult
        trail = ep + av * trail_off
        end = min(idx + max_c + 1, len(close))
        fut = close[idx:end]
        be = False
        hs, ht = len(fut), len(fut)
        for j in range(1, len(fut)):
            if not be and fut[j] >= trail:
                be = True
                stop = ep
            if fut[j] <= stop:
                hs = j
                reasons[i] = "stop_loss"
                break
            if fut[j] >= tp:
                ht = j
                reasons[i] = "take_profit"
                break
        ej = min(hs, ht, len(fut) - 1)
        profits[i] = (fut[ej] - ep) / ep

    # SHORT
    for i, idx in enumerate(short_idx):
        ep = close[idx]
        av = atr[idx]
        stop = ep + av * stop_mult
        tp = ep - av * tp_mult
        trail = ep - av * trail_off
        end = min(idx + max_c + 1, len(close))
        fut = close[idx:end]
        be = False
        hs, ht = len(fut), len(fut)
        for j in range(1, len(fut)):
            if not be and fut[j] <= trail:
                be = True
                stop = ep
            if fut[j] >= stop:
                hs = j
                reasons[len(long_idx) + i] = "stop_loss"
                break
            if fut[j] <= tp:
                ht = j
                reasons[len(long_idx) + i] = "take_profit"
                break
        ej = min(hs, ht, len(fut) - 1)
        profits[len(long_idx) + i] = (ep - fut[ej]) / ep

    return {"profits": profits, "n": n, "reasons": reasons}


# ═══════════════════════════════════════════════════════════════════
# 3. HEATMAP SWEEP (paralelizado con joblib)
# ═══════════════════════════════════════════════════════════════════

def _eval_combo(args: tuple) -> dict:
    """Evalúa UNA combinación de parámetros. Función de top-level para joblib."""
    ohlcv, params, fixed = args
    try:
        full = {**fixed, **params}
        ind = compute_indicators(ohlcv, **full)
        entries = generate_entries(ind, **full)
        sim = simulate_trades(
            ohlcv["Close"].values, entries, ind["atr"].values, **full,
        )
        n = sim["n"]
        if n < MIN_TRADES:
            return {**params, "trades": n, "score": -1.0}

        p = sim["profits"]
        gp = p[p > 0].sum()
        gl = abs(p[p < 0].sum())
        pf = gp / gl if gl > 0 else 99.0
        wr = (p > 0).mean()
        ap = p.mean()
        score = pf * wr * (1 + abs(ap))
        if pf < PF_FLOOR:
            score *= 0.5

        ec = {r: int((sim["reasons"] == r).sum()) for r in ["stop_loss", "take_profit", "time_exit"]}

        return {
            **params,
            "trades": n,
            "wr": round(wr, 4),
            "pf": round(pf, 4),
            "avg_p": round(ap, 6),
            "score": round(score, 4),
            "stop": ec.get("stop_loss", 0),
            "tp": ec.get("take_profit", 0),
            "time": ec.get("time_exit", 0),
        }
    except Exception:
        return {**params, "trades": 0, "score": -1.0}


def build_grid(config: dict, max_combos: int = 100_000) -> list[dict]:
    """Construye grid de parámetros. Sampling si excede max_combos."""
    keys, vals = [], []
    for k, (lo, hi, step) in config.items():
        keys.append(k)
        if isinstance(step, float):
            v = np.round(np.arange(lo, hi + step / 2, step), 4).tolist()
        else:
            v = list(range(lo, hi + 1, step))
        vals.append(v)

    total = math.prod(len(v) for v in vals)
    print(f"[grid] Total combos: {total:,}")
    if total <= max_combos:
        import itertools
        return [dict(zip(keys, c)) for c in itertools.product(*vals)]
    else:
        print(f"[grid] Sampling {max_combos:,} random combos...")
        rng = random.Random(42)
        seen: set = set()
        result = []
        while len(result) < max_combos:
            idx = tuple(rng.randint(0, len(v) - 1) for v in vals)
            if idx not in seen:
                seen.add(idx)
                result.append(dict(zip(keys, [vals[i][idx[i]] for i in range(len(keys))])))
        return result


def heatmap_sweep(
    ohlcv: pd.DataFrame,
    grid: list[dict],
    n_jobs: int = N_JOBS,
) -> pd.DataFrame:
    """Heatmap paralelizado."""
    print(f"[heatmap] Evaluating {len(grid):,} combos on {n_jobs} cores...")
    t0 = time.time()

    from joblib import Parallel, delayed
    args_list = [(ohlcv, p, FIXED_PARAMS) for p in grid]
    results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(_eval_combo)(a) for a in args_list
    )

    t1 = time.time()
    print(f"[heatmap] Done in {(t1 - t0) / 60:.1f} min")

    df = pd.DataFrame(results).sort_values("score", ascending=False).reset_index(drop=True)
    print(f"[heatmap] Positive-score combos: {(df['score'] > 0).sum()} / {len(df)}")

    # Merge fixed params
    for k, v in FIXED_PARAMS.items():
        if k not in df.columns:
            df[k] = v

    return df


# ═══════════════════════════════════════════════════════════════════
# 4. WALK-FORWARD ANALYSIS (paralelizado)
# ═══════════════════════════════════════════════════════════════════

def _eval_split(args: tuple) -> dict:
    """Evalúa un split de WFA. Top-level para joblib."""
    ohlcv_slice, params, fixed = args
    try:
        full = {**fixed, **params}
        ind = compute_indicators(ohlcv_slice, **full)
        entries = generate_entries(ind, **full)
        sim = simulate_trades(
            ohlcv_slice["Close"].values, entries, ind["atr"].values, **full,
        )
        if sim["n"] < 3:
            return {"trades": 0, "pf": 0.0}

        p = sim["profits"]
        gp = p[p > 0].sum()
        gl = abs(p[p < 0].sum())
        pf = gp / gl if gl > 0 else 0.0
        return {"trades": sim["n"], "pf": round(pf, 4)}
    except Exception:
        return {"trades": 0, "pf": 0.0}


def walk_forward(
    ohlcv: pd.DataFrame,
    best_params: list[dict],
    n_splits: int = 6,
    n_jobs: int = N_JOBS,
) -> pd.DataFrame:
    """Walk-Forward Analysis con splits temporales."""
    n = len(ohlcv)
    split_size = n // (n_splits + 1)
    results = []

    for sp in range(n_splits):
        train_end = split_size * (sp + 1)
        test_start = train_end
        test_end = min(test_start + split_size, n)

        train = ohlcv.iloc[:train_end]
        test = ohlcv.iloc[test_start:test_end]

        print(f"[wfa] Split {sp + 1}/{n_splits}: train={train.index[0]:%m-%d}→{train.index[-1]:%m-%d}  "
              f"test={test.index[0]:%m-%d}→{test.index[-1]:%m-%d}")

        from joblib import Parallel, delayed
        train_args = [(train, p, FIXED_PARAMS) for p in best_params]
        test_args = [(test, p, FIXED_PARAMS) for p in best_params]

        train_res = Parallel(n_jobs=n_jobs)(delayed(_eval_split)(a) for a in train_args)
        test_res = Parallel(n_jobs=n_jobs)(delayed(_eval_split)(a) for a in test_args)

        train_pfs = [r["pf"] for r in train_res if r["pf"] > 0]
        test_pfs = [r["pf"] for r in test_res if r["pf"] > 0]

        for pi, (tr, te) in enumerate(zip(train_res, test_res)):
            if tr["trades"] >= 3 and te["trades"] >= 3:
                results.append({
                    "split": sp,
                    "param_set": pi,
                    "train_pf": tr["pf"],
                    "test_pf": te["pf"],
                    "train_trades": tr["trades"],
                    "test_trades": te["trades"],
                })

    df = pd.DataFrame(results)
    if len(df) == 0:
        return df

    # Robustness metrics
    print(f"\n[wfa] === ROBUSTNESS ===")
    survival = (df["test_pf"] > 1.0).mean()
    avg_test_pf = df["test_pf"].mean()
    avg_train_pf = df["train_pf"].mean()
    print(f"  Survival rate (test PF > 1.0): {survival:.1%}")
    print(f"  Avg test PF: {avg_test_pf:.3f}")
    print(f"  Avg train PF: {avg_train_pf:.3f}")
    print(f"  PF decay: {avg_train_pf - avg_test_pf:.3f}")

    return df


# ═══════════════════════════════════════════════════════════════════
# 5. LIGHTGBM TRAINING (GPU)
# ═══════════════════════════════════════════════════════════════════

def train_volatility_model(ohlcv: pd.DataFrame) -> dict:
    """Entrena LightGBM con GPU si disponible."""
    try:
        import lightgbm as lgb
    except ImportError:
        print("[ml] lightgbm not installed, skipping")
        return {}

    # Features simples
    df = ohlcv.copy()
    for p in [6, 12, 24, 48]:
        df[f"ret_{p}"] = df["Close"].pct_change(p)
        df[f"vol_{p}"] = df["Close"].pct_change().rolling(p).std()
        df[f"vr_{p}"] = df["Volume"] / df["Volume"].rolling(p).mean()

    df["rsi_14"] = _rsi_np(df["Close"].values, 14)
    df["atr_14"] = _atr_np(df["High"].values, df["Low"].values, df["Close"].values, 14)

    # Label: forward ATR change
    df["label"] = df["atr_14"].pct_change(6).shift(-6)

    df = df.dropna()
    if len(df) < 500:
        print(f"[ml] Insufficient data: {len(df)}")
        return {}

    feature_cols = [c for c in df.columns if c not in ["label", "Open", "High", "Low", "Close", "Volume"]]
    X, y = df[feature_cols].values, df["label"].values

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    params = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_estimators": 500,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1,
    }

    # GPU auto-detect
    try:
        import torch
        if torch.cuda.is_available():
            params["device"] = "gpu"
            params["gpu_platform_id"] = 0
            params["gpu_device_id"] = 0
            print("[ml] GPU detected — using LightGBM GPU")
    except ImportError:
        pass

    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    from sklearn.metrics import mean_squared_error, r2_score
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))
    print(f"[ml] LightGBM: RMSE={rmse:.6f}  R²={r2:.4f}")

    return {"rmse": rmse, "r2": r2, "model": model}


def _rsi_np(close: np.ndarray, period: int = 14) -> np.ndarray:
    delta = np.diff(close, prepend=close[0])
    gains = np.where(delta > 0, delta, 0)
    losses = np.where(delta < 0, -delta, 0)
    avg_g = pd.Series(gains).ewm(span=period, adjust=False).mean().values
    avg_l = pd.Series(losses).ewm(span=period, adjust=False).mean().values
    rs = avg_g / np.maximum(avg_l, 1e-10)
    return 100 - (100 / (1 + rs))


def _atr_np(high, low, close, period=14):
    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))),
    )
    tr[0] = high[0] - low[0]
    return pd.Series(tr).ewm(span=period, adjust=False).mean().values


# ═══════════════════════════════════════════════════════════════════
# 6. MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════

def main():
    pair = os.environ.get("KAGGLE_PAIR", "WLD_USDT_USDT")
    tf = os.environ.get("KAGGLE_TIMEFRAME", "15m")
    max_combos = int(os.environ.get("KAGGLE_MAX_COMBOS", "33000"))
    n_jobs = int(os.environ.get("KAGGLE_N_JOBS", str(N_JOBS)))

    print(f"{'=' * 60}")
    print(f"  QUANTUM-LAB :: KAGGLE OPTIMIZED")
    print(f"  Pair: {pair} | TF: {tf} | Cores: {n_jobs} | Combos: {max_combos:,}")
    print(f"{'=' * 60}\n")

    # ── 1. Load data ─────────────────────────────────────────────
    cache_dir = os.environ.get("KAGGLE_CACHE", str(OUT_DIR / "cache"))
    print(f"[1/5] Loading data (cache: {cache_dir})...")
    ohlcv = load_data(pair, tf, max_candles=20000, cache_dir=cache_dir)

    # ── 2. Heatmap sweep ─────────────────────────────────────────
    print("\n[2/5] Building parameter grid...")
    grid = build_grid(GRID_CONFIG, max_combos=max_combos)
    gc.collect()

    print("[2/5] Running heatmap sweep...")
    heatmap = heatmap_sweep(ohlcv, grid, n_jobs=n_jobs)

    # Save heatmap
    heatmap_path = OUT_DIR / f"heatmap_{pair}.csv"
    heatmap.to_csv(heatmap_path, index=False)
    print(f"[2/5] Heatmap saved: {heatmap_path} ({len(heatmap)} rows)")

    # Top zones
    positive = heatmap[heatmap["score"] > 0]
    if len(positive) > 0:
        print(f"\nTop 5 hot zones:")
        for i, (_, r) in enumerate(positive.head(5).iterrows()):
            print(
                f"  #{i + 1}: score={r['score']:.4f}  PF={r['pf']:.3f}  "
                f"WR={r['wr']:.3f}  trades={r['trades']}  "
                f"os={r.get('stochrsi_oversold','?'):.0f}  "
                f"ob={r.get('stochrsi_overbought','?'):.0f}  "
                f"cvd={r.get('cvd_threshold','?'):.3f}  "
                f"stop={r.get('stop','?'):.0f}  "
                f"TP={r.get('tp','?'):.0f}  "
                f"time={r.get('time','?'):.0f}"
            )

        # Save hot zones
        hot_path = OUT_DIR / f"hot_zones_{pair}.csv"
        positive.head(max(50, len(positive) // 20)).to_csv(hot_path, index=False)
        print(f"[2/5] Hot zones saved: {hot_path}")

    gc.collect()

    # ── 3. ML training ───────────────────────────────────────────
    print("\n[3/5] Training ML models...")
    ml_result = train_volatility_model(ohlcv)

    # ── 4. Walk-Forward ──────────────────────────────────────────
    print("\n[4/5] Running Walk-Forward Analysis...")
    if len(positive) > 0:
        best_sets = positive.head(20).to_dict("records")
        wfa = walk_forward(ohlcv, best_sets, n_splits=6, n_jobs=n_jobs)
        if len(wfa) > 0:
            wfa_path = OUT_DIR / f"wfa_{pair}.csv"
            wfa.to_csv(wfa_path, index=False)
            print(f"[4/5] WFA results saved: {wfa_path}")

    gc.collect()

    # ── 5. Summary ───────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  PIPELINE COMPLETE")
    print(f"  Outputs: {OUT_DIR}")
    print(f"{'=' * 60}")

    # List output files
    for f in OUT_DIR.glob(f"*{pair}*"):
        print(f"  {f.name} ({f.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
