# quantum-lab :: KAGGLE OPTIMIZED

## Cómo usar en Kaggle

### Opción 1: Notebook + Script como Dataset (recomendado)

1. **Sube los datos a Kaggle**
   - Crea un Dataset Kaggle con los feathers: `WLD_USDT_USDT-15m-futures.feather`
   - Dataset name: `wld-futures-data`

2. **Sube el código a Kaggle**
   - Crea otro Dataset con `kaggle_optimized.py`
   - Dataset name: `quantum-lab-src`

3. **Crea un Notebook**
   - Añade ambos Datasets como inputs
   - Pega el contenido de `kaggle_notebook.ipynb`
   - **Activa GPU** (Settings → Accelerator → GPU P100)
   - Ejecuta todas las celdas
   - Descarga los CSVs de `/kaggle/working/`

### Opción 2: Notebook monolítico

Copia TODO el contenido de `kaggle_optimized.py` en una celda del notebook y ejecuta.

### Opción 3: Local (test)

```bash
# Simula el entorno Kaggle localmente
export KAGGLE_PAIR=WLD_USDT_USDT
export KAGGLE_TIMEFRAME=15m
export KAGGLE_MAX_COMBOS=5000  # reducido para test
python kaggle/kaggle_optimized.py
```

## Optimizaciones para Kaggle

| Técnica | Detalle |
|---|---|
| **joblib Parallel** | `n_jobs=-1` usa TODOS los cores (funciona en Linux) |
| **LightGBM GPU** | Auto-detecta CUDA, `device='gpu'` para training 40x más rápido |
| **Numpy puro** | Sin TA-Lib (no disponible en Kaggle). RSI/ATR/EMA implementados con numpy |
| **Grid sampling** | Si el grid completo excede `max_combos`, samplea aleatoriamente |
| **Checkpointing** | Resultados guardados como CSV en cada etapa |
| **GC collect** | Libera memoria entre etapas (16GB RAM en Kaggle) |

## Grid de parámetros

```python
GRID_CONFIG = {
    "stochrsi_oversold": (8, 35, 3),      # 10 valores
    "stochrsi_overbought": (70, 90, 2),    # 11 valores
    "cvd_threshold": (0.05, 0.50, 0.05),  # 10 valores
    "atr_stop_mult": (1.5, 4.0, 0.5),     # 6 valores
    "atr_trail_offset": (1.0, 3.0, 0.5),  # 5 valores
}
```

Total: ~33,000 combos. En Kaggle con 4 cores: ~8-12 minutos.

## Outputs

Los CSVs se guardan en `/kaggle/working/`:
- `heatmap_WLD_USDT_USDT.csv` — todas las combos con score
- `hot_zones_WLD_USDT_USDT.csv` — top 5% para FreqAI
- `wfa_WLD_USDT_USDT.csv` — Walk-Forward Analysis por split
