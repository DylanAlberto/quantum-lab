# quantum-lab
# ===========
# Arquitectura inversa impulsada por datos para trading algorítmico.
#
# Mapa conceptual:
#
#   raw_data/ → [vectorbt heatmaps] → zone_params/
#       ↓                                ↓
#   [FreqAI models] ←────────── zone_params + features
#       ↓
#   [Walk-Forward Validation]
#       ↓
#   deployable_strategy/ → Freqtrade

__version__ = "0.1.0"
