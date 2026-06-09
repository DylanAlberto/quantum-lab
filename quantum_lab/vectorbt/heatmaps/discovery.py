"""
Heatmap discovery engine — mapea millones de combinaciones de parámetros
para encontrar zonas de calor estadísticamente rentables.

Usa vectorbt para simulación ultra-rápida sobre arrays numpy.
Escala linealmente con núcleos de CPU (joblib Parallel).
"""
from __future__ import annotations

import itertools
import warnings
from typing import Any

import numpy as np
import pandas as pd

from quantum_lab.vectorbt.strategies.core import compute_indicators, generate_entries, simulate_trades_vectorized

warnings.filterwarnings("ignore")


def _param_grid(heatmap_config: dict[str, tuple], max_combos: int = 50000) -> list[dict[str, Any]]:
    """Expand the config into a flat list of parameter dicts, sampled.

    For large grids (> *max_combos*) we random-sample to keep memory bounded.
    """
    import random

    keys = []
    value_lists = []
    for key, (lo, hi, step) in heatmap_config.items():
        keys.append(key)
        if isinstance(step, float):
            values = np.round(np.arange(lo, hi + step / 2, step), 4).tolist()
        else:
            values = list(range(lo, hi + 1, step))
        value_lists.append(values)

    # Calculate full grid size
    full_size = 1
    for vl in value_lists:
        full_size *= len(vl)

    if full_size <= max_combos:
        # Exhaustive enumeration
        combos = list(itertools.product(*value_lists))
    else:
        # Random sampling: draw max_combos unique combinations
        print(f"[heatmap] Full grid: {full_size:,} combos. Sampling {max_combos:,}...")
        seen = set()
        combos = []
        rng = random.Random(42)
        max_attempts = max_combos * 5
        attempts = 0
        while len(combos) < max_combos and attempts < max_attempts:
            idx = tuple(rng.randint(0, len(vl) - 1) for vl in value_lists)
            if idx not in seen:
                seen.add(idx)
                combo = tuple(value_lists[i][idx[i]] for i in range(len(keys)))
                combos.append(combo)
            attempts += 1

    return [dict(zip(keys, vals)) for vals in combos]


def _score_params(
    ohlcv: pd.DataFrame,
    params: dict[str, Any],
    *,
    min_trades: int = 30,
    pf_floor: float = 1.15,
) -> dict[str, Any]:
    """Evaluate one param combo con simulacion realista (ATR stop, TP, breakeven, time-exit)."""
    try:
        df = compute_indicators(ohlcv, **{k: v for k, v in params.items()
                                          if k in _INDICATOR_KEYS})
        df = generate_entries(df, **{k: v for k, v in params.items()
                                      if k in _ENTRY_KEYS})

        entries_long = df["enter_long"].values
        entries_short = df["enter_short"].values
        n_entries = int(entries_long.sum() + entries_short.sum())
        if n_entries < min_trades:
            return {**params, "total_trades": n_entries, "score": -1.0}

        # Simular trades con stops reales
        profits, durations, reasons, prices = simulate_trades_vectorized(
            ohlcv["Close"].values, entries_long, entries_short, df["atr"].values,
            atr_stop_mult=params.get("atr_stop_mult", 2.5),
            atr_tp_mult=params.get("atr_tp_mult", 4.0),
            atr_trail_offset=params.get("atr_trail_offset", 2.0),
            max_candles=params.get("max_candles", 16),
        )

        n_trades = len(profits)
        if n_trades < min_trades:
            return {**params, "total_trades": n_trades, "score": -1.0}

        gp = profits[profits > 0].sum()
        gl = abs(profits[profits < 0].sum())
        pf = gp / gl if gl > 0 else 99.0
        wr = (profits > 0).mean()
        ap = profits.mean()
        score = pf * wr * (1 + abs(ap))
        if pf < pf_floor:
            score *= 0.5

        ec = {"stop": int((reasons == "stop_loss").sum()),
              "tp": int((reasons == "take_profit").sum()),
              "time": int((reasons == "time_exit").sum())}

        return {
            **params, "total_trades": n_trades, "win_rate": round(wr, 4),
            "profit_factor": round(pf, 4), "avg_profit": round(ap, 6),
            "score": round(score, 4), "stop_losses": ec["stop"],
            "take_profits": ec["tp"], "time_exits": ec["time"],
        }
    except Exception as e:
        return {**params, "total_trades": 0, "score": -1.0}


_INDICATOR_KEYS = {"stochrsi_k", "stochrsi_d", "cvd_delta_period", "cvd_threshold", "atr_period"}
_ENTRY_KEYS = {"stochrsi_oversold", "stochrsi_overbought"}
_SIM_KEYS = {"atr_stop_mult", "atr_tp_mult", "atr_trail_offset", "max_candles"}


def run_heatmap_sweep(
    ohlcv: pd.DataFrame,
    heatmap_config: dict[str, tuple] | None = None,
    *,
    max_combos: int = 50000,
    min_trades: int = 30,
    pf_floor: float = 1.15,
) -> pd.DataFrame:
    """
    Sweep all parameter combinations and return scored results.

    Parameters
    ----------
    ohlcv : pd.DataFrame
        Columns: Open, High, Low, Close, Volume.
    heatmap_config : dict, optional
        If None, uses config.settings.HEATMAP.

    Returns
    -------
    pd.DataFrame with one row per parameter combo, sorted by score desc.
    """
    if heatmap_config is None:
        from quantum_lab.config.settings import HEATMAP
        heatmap_config = HEATMAP

    print(f"[heatmap] Expanding parameter grid...")
    grid = _param_grid(heatmap_config, max_combos=max_combos)
    print(f"[heatmap] Total combinations to evaluate: {len(grid):,}")

    # Sequential evaluation (Parallel hang con TA-Lib en Windows)
    results = []
    step = max(1, len(grid) // 20)
    for i, p in enumerate(grid):
        results.append(_score_params(ohlcv, p, min_trades=min_trades, pf_floor=pf_floor))
        if (i + 1) % step == 0:
            print(f"[heatmap] {i+1}/{len(grid)} combos ({100*(i+1)//len(grid)}%)")

    df = pd.DataFrame(results)
    df = df.sort_values("score", ascending=False).reset_index(drop=True)

    print(f"[heatmap] Sweep complete. {len(df)} combos evaluated.")
    print(f"[heatmap] Top score: {df['score'].iloc[0]:.4f}")

    return df


def extract_hot_zones(
    heatmap_df: pd.DataFrame,
    *,
    top_pct: float = 0.05,
) -> pd.DataFrame:
    """
    Extract the top *top_pct* % of parameter combinations (hot zones).

    Returns a DataFrame of the elite parameter sets for FreqAI training.
    """
    n = max(1, int(len(heatmap_df) * top_pct))
    zones = heatmap_df.head(n).copy()
    zones = zones[zones["score"] > 0]
    print(f"[heatmap] Hot zones extracted: {len(zones)} parameter sets")
    return zones
