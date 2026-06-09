# quantum-lab

Arquitectura inversa para trading algorítmico. Pipeline completo:

**Kaggle-optimized:** heatmap paralelizado → LightGBM GPU → Walk-Forward Analysis.

## Uso en Kaggle

1. Crea notebook en Kaggle
2. Copia el contenido de `kaggle/kaggle_optimized.py` en una celda
3. Ejecuta — descarga datos automáticamente desde Binance API pública
4. Resultados en `/kaggle/working/`

```python
# O una línea:
%run kaggle/kaggle_optimized.py
```

## Dependencias

```
pip install pandas numpy requests joblib scikit-learn lightgbm
```

Sin TA-Lib, sin feather, sin API keys. Todo numpy puro.
