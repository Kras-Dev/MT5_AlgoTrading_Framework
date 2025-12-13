from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from feature_generation.feature_engineering import FeatureEngineer
from hmm_modeling.hmm_model import HMMManager
from mt5_connector.data_loader import DataLoader


class LivePredictor:
    """Правильный live без переобучения:
    - predict_live_row работает с уже поднятым pipeline (trainer + HMM);
    - fast_live_predict работает от сохранённого .pkl и MT5.
    """

    def __init__(self, model_trainer=None, hmm_manager=None, features=None):
        self.model_trainer = model_trainer
        self.hmm_manager = hmm_manager
        self.features = features or []

    # -------- ВАРИАНТ 1: live внутри текущего процесса --------
    def predict_live_row(self, live_row_series: pd.Series, prev_close: float) -> dict:
        """Прогноз по одной строке, когда trainer и HMM уже в памяти."""
        if self.model_trainer is None or self.hmm_manager is None:
            raise ValueError("model_trainer и hmm_manager должны быть переданы в LivePredictor")

        live_row_df = live_row_series.to_frame().T.copy()
        live_row_df = self.hmm_manager.transform_live(live_row_df, prev_close)

        prediction_array, probs_array = self.model_trainer.predict(live_row_df, self.features)
        prediction = prediction_array.item()
        prob_buy = probs_array.item()
        signal = "🟢 BUY" if prediction == 1 else "🔴 SELL"

        return {
            'time': live_row_df['time'].iloc[0],
            'close': live_row_df['close'].iloc[0],
            'signal': signal,
            'confidence': prob_buy if prediction == 1 else 1 - prob_buy,
            'probs_raw': probs_array,
        }

    # -------- ВАРИАНТ 2: быстрый live из сохранённой модели --------
    @staticmethod
    def load_model(symbol: str):
        """Загружает сохранённый ансамбль и метаданные."""
        model_path = f"optuna_models/trained_{symbol}_v1.pkl"
        print(f"[LivePredictor] Пытаемся загрузить: {model_path}")

        if not Path(model_path).exists():
            print("[LivePredictor] ❌ Файл не найден")
            return None

        data = joblib.load(model_path)
        if not isinstance(data, dict):
            print("[LivePredictor] Ожидался dict, а не", type(data))
            return None

        try:
            oos = float(data.get("oos_accuracy", 0.0))
        except Exception as e:
            print("[LivePredictor] Не удалось привести oos_accuracy к float:", e)
            return None

        if oos <= 0:
            print("[LivePredictor] OOS <= 0, считаем модель невалидной")
            return None

        print("[LivePredictor] ✅ Модель валидна, OOS =", oos)

        return {
            "models": data["ensemble_models"],
            "features": data["feature_names"],
            "oos_accuracy": oos,
        }

    @staticmethod
    def fast_live_predict(symbol: str, timeframe: int, count: int = 40):
        model_data = LivePredictor.load_model(symbol)
        if not model_data:
            print("❌ Нет валидной модели")
            return None

        hmm_path = f"optuna_models/hmm_{symbol}_v1.pkl"
        if not Path(hmm_path).exists():
            print("❌ HMM файл не найден:", hmm_path)
            return None

        try:
            loader = DataLoader()
            df_raw = loader.load_mt5_data(symbol, timeframe, count)
            if df_raw is None or len(df_raw) < 20:
                print("❌ Нет данных MT5")
                return None

            engineer = FeatureEngineer()
            df_features = engineer.generate_features(df_raw)
            if df_features.empty:
                print("❌ Ошибка генерации фич")
                return None

            # 🔥 HMM ПРИМЕНЯЕМ К БАТЧУ
            hmm_manager = HMMManager.load(hmm_path)
            df_hmm = hmm_manager.transform(df_features)  # ← НОВЫЙ ШАГ

            required_features = model_data['features']
            missing = [f for f in required_features if f not in df_hmm.columns]
            if missing:
                print("❌ В live нет фич:", missing)
                return None

            live_row = df_hmm[required_features].iloc[-1].values.reshape(1, -1)

            # Ансамбль
            predictions = []
            for model in model_data['models']:
                proba = model.predict_proba(live_row)[0]
                predictions.append(proba)

            avg_proba = np.mean(predictions, axis=0)
            pred = int(np.argmax(avg_proba))
            confidence = float(np.max(avg_proba))
            # ДОБАВЛЯЕМ time и close ИЗ df_hmm
            last_time = df_hmm['time'].iloc[-1]
            last_close = df_hmm['close'].iloc[-1]

            return {
                'time': last_time,
                'close': last_close,
                'signal': '🟢 BUY' if pred == 1 else '🔴 SELL',
                'confidence': confidence,
                'position': pred,
                'oos_accuracy': model_data['oos_accuracy'],
            }

        except Exception as e:
            print(f"💥 Ошибка предсказания: {e}")
            return None