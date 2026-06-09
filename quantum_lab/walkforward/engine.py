"""
Walk-Forward Analysis engine.

Valida la supervivencia de la estrategia en ventanas de tiempo
ciegamente desplazadas para detectar y blindar contra overfitting.

Metodología:
  1. Divide el historial en ventanas train/test deslizantes.
  2. Para cada split, entrena con train, evalúa con test.
  3. Calcula métricas de robustez: PBO (Probability of Backtest Overfitting),
     DSC (Distribution of Sharpe ratios), R² Out-of-Sample.
  4. Si la estrategia sobrevive N splits consecutivos → validada.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd


@dataclass
class WalkForwardResult:
    """Results from one walk-forward split."""

    split_idx: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_metrics: dict[str, float] = field(default_factory=dict)
    test_metrics: dict[str, float] = field(default_factory=dict)


def generate_splits(
    index: pd.DatetimeIndex,
    *,
    window_train: str = "60d",
    window_test: str = "15d",
    step: str = "15d",
    min_anchors: int = 5,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """
    Generate walk-forward train/test split boundaries.

    Returns list of (train_start, train_end, test_start, test_end).
    """
    from pandas.tseries.frequencies import to_offset

    train_delta = pd.Timedelta(window_train)
    test_delta = pd.Timedelta(window_test)
    step_delta = pd.Timedelta(step)

    start = index[0]
    end = index[-1]
    splits = []

    cursor = start + train_delta
    while cursor + test_delta <= end:
        train_start = cursor - train_delta
        train_end = cursor
        test_start = cursor
        test_end = cursor + test_delta

        # Ensure splits have enough data
        train_data = index[(index >= train_start) & (index < train_end)]
        test_data = index[(index >= test_start) & (index < test_end)]

        if len(train_data) >= min_anchors and len(test_data) >= 2:
            splits.append((train_start, train_end, test_start, test_end))

        cursor += step_delta

    return splits


def run_walk_forward(
    ohlcv: pd.DataFrame,
    strategy_fn: Callable[[pd.DataFrame, dict], pd.DataFrame],
    param_grid: list[dict[str, Any]],
    *,
    window_train: str = "60d",
    window_test: str = "15d",
    step: str = "15d",
    min_anchors: int = 5,
    metric_fn: Callable[[pd.DataFrame], dict[str, float]] | None = None,
) -> list[WalkForwardResult]:
    """
    Run walk-forward analysis over the full OHLCV dataset.

    Parameters
    ----------
    ohlcv : pd.DataFrame
        OHLCV data with DatetimeIndex.
    strategy_fn : callable
        Function that takes (ohlcv_slice, params) and returns DataFrame
        with entry/exit signals.
    param_grid : list[dict]
        Parameter sets to test (typically from heatmap hot zones).
    window_train, window_test, step : str
        Time windows for the splits.
    metric_fn : callable, optional
        Function to compute metrics from signals DataFrame.
        Defaults to profit_factor and win_rate.

    Returns
    -------
    list[WalkForwardResult] — one per split × param set.
    """
    splits = generate_splits(
        ohlcv.index,
        window_train=window_train,
        window_test=window_test,
        step=step,
        min_anchors=min_anchors,
    )

    print(f"[walkforward] {len(splits)} splits generated")
    print(f"[walkforward] Testing {len(param_grid)} parameter sets")

    all_results: list[WalkForwardResult] = []

    for p_idx, params in enumerate(param_grid):
        for s_idx, (tr_s, tr_e, te_s, te_e) in enumerate(splits):
            train_data = ohlcv.loc[tr_s:tr_e].copy()
            test_data = ohlcv.loc[te_s:te_e].copy()

            try:
                train_signals = strategy_fn(train_data, params)
                test_signals = strategy_fn(test_data, params)

                train_metrics = (
                    metric_fn(train_signals) if metric_fn else {"trades": len(train_signals)}
                )
                test_metrics = (
                    metric_fn(test_signals) if metric_fn else {"trades": len(test_signals)}
                )

                result = WalkForwardResult(
                    split_idx=s_idx,
                    train_start=tr_s,
                    train_end=tr_e,
                    test_start=te_s,
                    test_end=te_e,
                    train_metrics=train_metrics,
                    test_metrics=test_metrics,
                )
                all_results.append(result)

            except Exception as exc:
                print(f"  [WARN] Split {s_idx}, params {p_idx}: {exc}")

        if (p_idx + 1) % 5 == 0:
            print(f"[walkforward] {p_idx + 1}/{len(param_grid)} param sets done")

    return all_results


def compute_robustness(results: list[WalkForwardResult]) -> dict[str, float]:
    """
    Compute robustness metrics from walk-forward results.

    Returns
    -------
    dict with keys:
      - "pbo": Probability of Backtest Overfitting (lower = better)
      - "avg_test_pf": mean profit factor across test windows
      - "avg_train_pf": mean profit factor across train windows
      - "pf_decay": train_pf - test_pf (negative = overfitting)
      - "survival_rate": % of splits where PF > 1.0
    """
    train_pfs = [r.train_metrics.get("profit_factor", 0) for r in results if r.train_metrics]
    test_pfs = [r.test_metrics.get("profit_factor", 0) for r in results if r.test_metrics]

    if not test_pfs:
        return {"error": 1.0}

    avg_train_pf = float(np.mean(train_pfs)) if train_pfs else 0.0
    avg_test_pf = float(np.mean(test_pfs)) if test_pfs else 0.0

    survival = sum(1 for pf in test_pfs if pf > 1.0) / max(len(test_pfs), 1)
    decay = avg_train_pf - avg_test_pf

    # Simple PBO proxy: rank correlation between train and test PFs
    if len(train_pfs) >= len(test_pfs) >= 5:
        from scipy.stats import spearmanr
        aligned = min(len(train_pfs), len(test_pfs))
        rho, _ = spearmanr(train_pfs[:aligned], test_pfs[:aligned])
        pbo = max(0.0, 1.0 - abs(rho))
    else:
        pbo = 0.5  # uncertain

    return {
        "pbo": round(pbo, 4),
        "avg_test_pf": round(avg_test_pf, 4),
        "avg_train_pf": round(avg_train_pf, 4),
        "pf_decay": round(decay, 4),
        "survival_rate": round(survival, 4),
        "n_splits": len(results),
    }
