import os
from pathlib import Path

import MetaTrader5 as mt5
import joblib

from hmm_modeling.hmm_model import HMMManager
from ml_pipeline import run_pipeline
from signal_generation.live_predictor import LivePredictor

if __name__ == "__main__":
    SYMBOL = "EURUSDrfd"
    TIMEFRAME = mt5.TIMEFRAME_D1
    LOOKBACK = 2000
    BACK = 40

    os.makedirs("optuna_models", exist_ok=True)
    model_data = LivePredictor.load_model(SYMBOL)
    if model_data:
        print(f"✅ {SYMBOL}: OOS {model_data['oos_accuracy']:.1%}")
        signal = LivePredictor.fast_live_predict(SYMBOL, TIMEFRAME, BACK)
        print(f"🟢 LIVE: {signal['signal']} ({signal['confidence']:.1%})")
    else:
        print("🔄 Нет модели → Полное обучение")
        pipeline, signal = run_pipeline(SYMBOL, TIMEFRAME, LOOKBACK)


