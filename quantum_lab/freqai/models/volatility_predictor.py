"""
FreqAI-compatible model wrappers for volatility prediction
and dynamic trailing stop calibration.

Models are trained on the hot-zone features + labels from the
heatmap discovery phase, then exported for live FreqAI inference.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


class VolatilityPredictor:
    """
    LightGBM model that predicts forward volatility (ATR expansion/contraction).

    Trained on features from `build_features()` and labels = future ATR change.
    Used to calibrate dynamic trailing stop width in real-time.
    """

    def __init__(self, model_params: dict | None = None):
        self.model: lgb.LGBMRegressor | None = None
        self.model_params = model_params or {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 6,
            "num_leaves": 31,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "verbose": -1,
        }

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        test_size: float = 0.2,
    ) -> dict[str, float]:
        """Train the volatility model. Returns test metrics."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False
        )

        self.model = lgb.LGBMRegressor(**self.model_params)
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            eval_metric="rmse",
        )

        y_pred = self.model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = float(r2_score(y_test, y_pred))

        print(f"[VolatilityPredictor] RMSE={rmse:.6f}  R²={r2:.4f}")

        return {"rmse": rmse, "r2": r2}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict volatility expansion for latest features."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call .train() first.")
        return self.model.predict(X)

    def save(self, path: str | Path):
        """Serialize model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        print(f"[VolatilityPredictor] Saved to {path}")

    def load(self, path: str | Path):
        """Load serialized model."""
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        print(f"[VolatilityPredictor] Loaded from {path}")


class DynamicTrailingStop:
    """
    Calibrates ATR stop multiplier based on predicted volatility.

    If VolatilityPredictor forecasts high volatility → widen stop.
    If low volatility → tighten stop (protect profits).
    """

    def __init__(
        self,
        base_stop_mult: float = 2.5,
        min_stop_mult: float = 1.5,
        max_stop_mult: float = 4.0,
    ):
        self.base = base_stop_mult
        self.min_ = min_stop_mult
        self.max_ = max_stop_mult

    def calibrate(
        self,
        predicted_vol_change: float,
        current_atr_ratio: float,
    ) -> float:
        """
        Compute the dynamic stop multiplier.

        Parameters
        ----------
        predicted_vol_change : float
            Model output: expected % change in ATR (+0.10 = +10%).
        current_atr_ratio : float
            Current ATR / ATR_MA (baseline). >1.0 = elevated volatility.

        Returns
        -------
        float : the calibrated ATR stop multiplier.
        """
        # Widen stop if volatility expected to increase
        vol_adjustment = predicted_vol_change * 3.0  # scale factor

        # Tighten stop if volatility is already elevated (shield logic)
        if current_atr_ratio > 1.3:
            vol_adjustment -= 0.5
        if current_atr_ratio > 1.5:
            vol_adjustment -= 1.0

        calibrated = self.base + vol_adjustment
        return float(np.clip(calibrated, self.min_, self.max_))

    def shield_loss(self, current_profit: float, atr_ratio: float) -> bool:
        """
        Return True if the loss shield should activate (emergency exit).

        Activates when:
        - ATR ratio > 2.0 (extreme volatility) AND trade is in drawdown.
        """
        if atr_ratio > 2.0 and current_profit < -0.03:
            return True
        return False
