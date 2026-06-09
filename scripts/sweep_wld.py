"""Heatmap WLD con scoring realista (ATR stops, TP, breakeven, time-exit)."""
import sys, time
sys.path.insert(0, r'C:\Users\dylan\tradia\quantum-lab')
sys.stdout.reconfigure(line_buffering=True)

import pandas as pd
from quantum_lab.data.connectors.exchange import BinanceFutures
from quantum_lab.vectorbt.heatmaps.discovery import run_heatmap_sweep, extract_hot_zones
from quantum_lab.config.settings import HEATMAP

connector = BinanceFutures()
ohlcv = connector.fetch_ohlcv("WLD/USDT:USDT", timeframe="15m")
ohlcv.columns = [c.capitalize() for c in ohlcv.columns]
print(f"[sweep] {len(ohlcv)} candles", flush=True)

# Usar SOLO los 3 params de entrada (oversold, overbought, cvd_threshold)
# Fijar los params de simulacion a los valores del baseline V24
SWEEP_CFG = {
    "stochrsi_oversold": (10, 38, 2),
    "stochrsi_overbought": (65, 90, 2),
    "cvd_threshold": (0.05, 0.50, 0.03),
}

# Fijos (baseline V24)
FIXED = {
    "stochrsi_k": 7, "stochrsi_d": 3, "cvd_delta_period": 10, "atr_period": 14,
    "atr_stop_mult": 2.5, "atr_trail_offset": 2.0, "max_candles": 16,
}

print(f"[sweep] Grid: {len(range(10,38,2))}x{len(range(65,90,2))}x{len([round(0.05+0.03*i,2) for i in range(15)])} combos", flush=True)
print(f"[sweep] Fixed sim params: stop={FIXED['atr_stop_mult']}x ATR, trail={FIXED['atr_trail_offset']}x, max={FIXED['max_candles']} candles", flush=True)

t0 = time.time()
results = run_heatmap_sweep(
    ohlcv, SWEEP_CFG,
    max_combos=50000, min_trades=10, pf_floor=1.0,
)
t1 = time.time()
print(f"[sweep] Done in {(t1-t0)/60:.1f} min", flush=True)

# Merge fixed params into results
for col, val in FIXED.items():
    if col not in results.columns:
        results[col] = val

positive = results[results["score"] > 0].sort_values("score", ascending=False)
print(f"[sweep] Positive-score combos: {len(positive)}", flush=True)

if len(positive) > 0:
    print(f"\nTop 10 zonas calientes:", flush=True)
    for i, (_, r) in enumerate(positive.head(10).iterrows()):
        print(
            f"  #{i+1}: score={r['score']:.3f}  PF={r['profit_factor']:.3f}  "
            f"WR={r['win_rate']:.3f}  trades={r['total_trades']}  "
            f"os={r['stochrsi_oversold']:.0f}  ob={r['stochrsi_overbought']:.0f}  "
            f"cvd={r['cvd_threshold']:.3f}  "
            f"stop={r['stop_losses']}  tp={r['take_profits']}  time={r['time_exits']}",
            flush=True,
        )

    # Save
    out = r'C:\Users\dylan\tradia\quantum-lab\vectorbt\heatmaps\sweep_wld_v2.csv'
    results.to_csv(out, index=False)
    print(f"\n[sweep] Saved to {out}", flush=True)

    # Extract hot zones for FreqAI training
    zones = extract_hot_zones(results, top_pct=0.05)
    zones_out = r'C:\Users\dylan\tradia\quantum-lab\vectorbt\heatmaps\hot_zones_WLD_USDT.csv'
    zones.to_csv(zones_out, index=False)
    print(f"[sweep] Hot zones ({len(zones)}) saved to {zones_out}", flush=True)
else:
    print(f"\n[sweep] No positive-score zones. All {len(results)} combos scored <= 0.", flush=True)
    print("Top 5 any score:", flush=True)
    for _, r in results.head(5).iterrows():
        print(f"  score={r['score']:.3f}  trades={r['total_trades']}  "
              f"os={r['stochrsi_oversold']:.0f}  ob={r['stochrsi_overbought']:.0f}",
              flush=True)
