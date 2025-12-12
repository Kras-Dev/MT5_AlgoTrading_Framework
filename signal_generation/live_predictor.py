from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from feature_generation.feature_engineering import FeatureEngineer

from mt5_connector.data_loader import DataLoader


class LivePredictor:
    """Правильный live без переобучения."""

    def __init__(self, model_trainer, hmm_manager, features):
        self.model_trainer = model_trainer
        self.hmm_manager = hmm_manager
        self.features = features

    def predict_live_row(self, live_row_series: pd.Series, prev_close: float) -> dict:
        live_row_df = live_row_series.to_frame().T.copy()
        live_row_df = self.hmm_manager.transform_live(live_row_df, prev_close)

        prediction_array, probs_array = self.model_trainer.predict(live_row_df, self.features)
        # Извлекаем отдельные значения из массивов numpy
        prediction = prediction_array.item()
        prob_buy = probs_array.item()
        signal = "🟢 BUY" if prediction == 1 else "🔴 SELL"

        return {
            'time': live_row_df['time'].iloc[0],
            'close': live_row_df['close'].iloc[0],
            'signal': signal,
            'confidence': prob_buy if prediction == 1 else 1 - prob_buy,
            'probs_raw': probs_array
        }

    @staticmethod
    def load_model(symbol: str):
        """Загружает ТОЛЬКО нужное для предсказания"""
        model_path = f"optuna_models/trained_{symbol}_v1.pkl"
        if not Path(model_path).exists():
            return None

        data = joblib.load(model_path)
        return {
            'models': data['ensemble_models'],
            'features': data['feature_names'],
            'oos_accuracy': data['oos_accuracy']
        }

    def fast_live_predict(self, symbol: str, timeframe: int, count: int = 40):
        """⚡ МГНОВЕННЫЙ прогноз"""
        model_data = LivePredictor.load_model(symbol)
        if not model_data:
            return None

        # Генерируем фичи
        loader = DataLoader()
        df_raw = loader.load_mt5_data(symbol, timeframe, count)
        engineer = FeatureEngineer()
        df_features = engineer.generate_features(df_raw)

        # БЕРЁМ ТОЧНО те же фичи что при обучении!
        live_row = df_features[model_data['features']].iloc[-1]

        # Предсказание (упрощённо)
        pred = np.argmax([model.predict(live_row) for model in model_data['models']])
        confidence = 0.65  # Упрощённо

        return {
            'signal': '🟢 BUY' if pred == 1 else '🔴 SELL',
            'confidence': confidence,
            'position': pred,
            'oos_accuracy': model_data['oos_accuracy']
        }
