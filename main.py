import os

import MetaTrader5 as mt5
import joblib

from ml_pipeline import run_pipeline
from signal_generation.live_predictor import LivePredictor



if __name__ == "__main__":
    SYMBOL = "EURUSDrfd"
    TIMEFRAME = mt5.TIMEFRAME_D1
    LOOKBACK = 2000
    BACK = 40

    os.makedirs("optuna_models", exist_ok=True)

    # data = joblib.load("optuna_models/hmm_EURUSDrfd_v1.pkl")
    # print("HMM keys:", data.keys())
    # 1. Пытаемся сделать быстрый прогноз
    signal = LivePredictor.fast_live_predict(SYMBOL, TIMEFRAME, BACK)

    # 2. Если не получилось — полное обучение
    if signal is None:
        print("🔄 Мгновенный прогноз невозможен → полное обучение")
        pipeline, signal = run_pipeline(SYMBOL, TIMEFRAME, LOOKBACK)
    else:
        print(f"🟢 LIVE: {signal['signal']} ({signal['confidence']:.1%}) "
              f"на {signal['time']} | close={signal['close']:.5f} | OOS={signal['oos_accuracy']:.1%}")

