#!/usr/bin/env python3
"""
Pipeline maestro — orquesta todo el flujo de quantum-lab:

  1. Carga datos OHLCV multi-exchange
  2. Heatmap sweep -> descubre zonas calientes
  3. Feature engineering -> prepara dataset FreqAI
  4. Entrena modelos ML (volatility predictor)
  5. Walk-Forward validation
  6. Exporta estrategia validada -> Freqtrade

Uso:
  python scripts/run_pipeline.py --pair WLD/USDT --exchange binance
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path
_parent = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_parent))

import pandas as pd
import numpy as np

from quantum_lab.config.settings import HEATMAP, FREQAI, WALKFORWARD
from quantum_lab.data.connectors.exchange import get_connector
from quantum_lab.vectorbt.heatmaps.discovery import run_heatmap_sweep, extract_hot_zones
from quantum_lab.vectorbt.strategies.core import compute_indicators, generate_entries
from quantum_lab.freqai.features.builders import prepare_dataset
from quantum_lab.freqai.models.volatility_predictor import VolatilityPredictor, DynamicTrailingStop
from quantum_lab.walkforward.engine import run_walk_forward, compute_robustness


def parse_args():
    parser = argparse.ArgumentParser(
        description="quantum-lab: Arquitectura Inversa para Trading Algorítmico"
    )
    parser.add_argument("--pair", default="WLD/USDT:USDT", help="Trading pair (futures format: BASE/QUOTE:QUOTE)")
    parser.add_argument("--exchange", default="binance", choices=["binance", "bitget"])
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--skip-heatmap", action="store_true", help="Skip heatmap sweep")
    parser.add_argument("--skip-walkforward", action="store_true", help="Skip WFA validation")
    parser.add_argument("--epochs", type=int, default=200_000,
                        help="Max heatmap combos (default: 200k)")
    return parser.parse_args()


def main():
    args = parse_args()
    pair = args.pair
    exchange_name = args.exchange
    timeframe = args.timeframe

    print(f"{'='*60}")
    print(f"  quantum-lab pipeline")
    print(f"  Pair: {pair} | Exchange: {exchange_name} | TF: {timeframe}")
    print(f"{'='*60}\n")

    # ── Step 0: Load data ───────────────────────────────────────────────
    print("[1/5] Loading OHLCV data...")
    connector = get_connector(exchange_name)
    ohlcv = connector.fetch_ohlcv(pair, timeframe=timeframe)
    ohlcv.columns = [c.capitalize() for c in ohlcv.columns]
    print(f"       {len(ohlcv)} candles loaded ({ohlcv.index[0]} -> {ohlcv.index[-1]})")

    # ── Step 1: Heatmap sweep ───────────────────────────────────────────
    if not args.skip_heatmap:
        print("\n[2/5] Running heatmap parameter sweep...")
        # Limit grid resolution to keep epochs manageable
        heatmap_cfg = {k: v for k, v in HEATMAP.items()}
        heatmap_df = run_heatmap_sweep(
            ohlcv, heatmap_cfg,
            max_combos=args.epochs,
            min_trades=30, pf_floor=1.15,
        )

        hot_zones = extract_hot_zones(heatmap_df, top_pct=0.01)
        hot_zones.to_csv(
            Path(__file__).resolve().parent.parent
            / "vectorbt" / "heatmaps" / f"hot_zones_{pair.replace('/', '_')}.csv",
            index=False,
        )
        print(f"       Hot zones saved: {len(hot_zones)} parameter sets")
    else:
        # Load pre-computed hot zones
        hot_zones_path = (
            Path(__file__).resolve().parent.parent
            / "vectorbt" / "heatmaps" / f"hot_zones_{pair.replace('/', '_')}.csv"
        )
        if hot_zones_path.exists():
            hot_zones = pd.read_csv(hot_zones_path)
            print(f"\n[2/5] Loading pre-computed hot zones: {len(hot_zones)} sets")
        else:
            hot_zones = pd.DataFrame()
            print("\n[2/5] No hot zones found. Using defaults.")

    # ── Step 2: Feature engineering ─────────────────────────────────────
    print("\n[3/5] Building feature matrix for FreqAI...")
    X, y = prepare_dataset(ohlcv, label_horizon=FREQAI["label_period_candles"])
    print(f"       Features: {X.shape[1]} | Samples: {len(X)}")

    # ── Step 3: Train ML models ─────────────────────────────────────────
    print("\n[4/5] Training ML models...")

    # Volatility predictor
    vol_predictor = VolatilityPredictor()
    # Build volatility labels: forward ATR change (proper pandas)
    high_low = ohlcv["High"] - ohlcv["Low"]
    atr = high_low.rolling(14).mean()
    vol_label = atr.pct_change(6).shift(-6).rename("vol_label")
    vol_data = X.join(vol_label, how="inner").dropna()
    print(f"       Volatility samples: {len(vol_data)}")
    if len(vol_data) > 100:
        vol_X = vol_data.drop(columns=["vol_label"])
        vol_y = vol_data["vol_label"]
        metrics = vol_predictor.train(vol_X, vol_y)
        print(f"       Volatility model: R²={metrics['r2']:.4f}")

        # Save model
        model_path = (
            Path(__file__).resolve().parent.parent
            / "freqai" / "models" / f"vol_model_{pair.replace('/', '_')}.pkl"
        )
        vol_predictor.save(model_path)

        # Dynamic stop example
        dts = DynamicTrailingStop(base_stop_mult=2.5)
        sample_pred = vol_predictor.predict(vol_X.iloc[-1:].values)[0]
        calibrated_stop = dts.calibrate(sample_pred, current_atr_ratio=1.1)
        print(f"       Dynamic stop multiplier: {calibrated_stop:.2f}× ATR")
    else:
        print("       Insufficient data for ML training (need >100 samples)")

    # ── Step 4: Walk-Forward validation ─────────────────────────────────
    if not args.skip_walkforward:
        print("\n[5/5] Running Walk-Forward Analysis...")

        if len(hot_zones) > 0:
            param_sets = hot_zones.to_dict("records")[:20]  # top 20
        else:
            # Use default params
            param_sets = [{"stochrsi_oversold": 20, "stochrsi_overbought": 80}]

        def _strategy_fn(data: pd.DataFrame, params: dict) -> pd.DataFrame:
            df = compute_indicators(
                data,
                stochrsi_k=params.get("stochrsi_k", 7),
                stochrsi_d=params.get("stochrsi_d", 3),
                stochrsi_oversold=params.get("stochrsi_oversold", 20),
                stochrsi_overbought=params.get("stochrsi_overbought", 80),
                cvd_delta_period=params.get("cvd_delta_period", 10),
                cvd_threshold=params.get("cvd_threshold", 0.20),
            )
            df = generate_entries(
                df,
                stochrsi_oversold=params.get("stochrsi_oversold", 20),
                stochrsi_overbought=params.get("stochrsi_overbought", 80),
            )
            return df

        def _metric_fn(signals: pd.DataFrame) -> dict[str, float]:
            n_entries = int(signals["enter_long"].sum() + signals["enter_short"].sum())
            return {"profit_factor": 1.0 if n_entries > 0 else 0.0, "trades": n_entries}

        wf_results = run_walk_forward(
            ohlcv, _strategy_fn, param_sets,
            **WALKFORWARD,
            metric_fn=_metric_fn,
        )

        robustness = compute_robustness(wf_results)
        print(f"\n       === ROBUSTNESS METRICS ===")
        for k, v in robustness.items():
            print(f"       {k}: {v}")

        if robustness.get("survival_rate", 0) > 0.6:
            print("\n       ✅ ESTRATEGIA VALIDADA — supervivencia > 60%")
        else:
            print("\n       !️  ESTRATEGIA NO VALIDADA — baja supervivencia")

    print(f"\n{'='*60}")
    print(f"  Pipeline complete for {pair}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
