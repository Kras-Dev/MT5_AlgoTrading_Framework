import os
from pathlib import Path

import MetaTrader5 as mt5

from ml_pipeline import run_pipeline
from mt5_connector.data_loader import DataLoader
from signal_generation.live_predictor import LivePredictor
from utils.back_test import backtest_historical_predictions_fast, optimize_thresholds
from utils.model_info import print_model_info, print_thresholds_info, print_final_decision

SYMBOL = "#LKOH"
TIMEFRAME = mt5.TIMEFRAME_H4
TRAINBARS = 2000
BACKTESTBARS = 600
PREDICTBARS = 20

def train_models(symbol: str, loader: DataLoader):
    model_path = Path(f"optuna_models/trained_{symbol}_v1.pkl")
    hmm_path = Path(f"optuna_models/hmm_{symbol}_v1.pkl")
    regime_path = Path(f"optuna_models/regime_{symbol}_v1.pkl")

    if model_path.exists() and hmm_path.exists() and regime_path.exists():
        print(f"[Main]: ✅ Модели для {symbol} уже есть, обучение пропускаем")
        print_model_info(symbol)
        return

    print(f"[Main]: ⚙️ Модели для {symbol} не найдены — запускаем обучение...")
    df_train = loader.load_mt5_data(symbol, TIMEFRAME, TRAINBARS)
    run_pipeline(symbol, df_train)


def backtest_and_optimize(symbol: str, loader: DataLoader):
    thresholds_path = Path(f"optuna_models/{symbol}_thresholds.json")

    if thresholds_path.exists():
        print(f"[Main]: ✅ Пороги для {symbol} уже есть, оптимизацию пропускаем")
        print_thresholds_info(symbol)
        return

    print(f"[Main]: ⚙️ Пороги для {symbol} не найдены — запускаем бэктест и Optuna...")
    df_back = loader.load_mt5_data(symbol, TIMEFRAME, BACKTESTBARS)

    diag = backtest_historical_predictions_fast(
        symbol,
        df_back,
        back_bars=80,
        max_predictions=80,
        buy_threshold=0.55,
        sell_threshold=0.45,
    )

    if "error" in diag:
        print(f"[Main]: DIAG: ошибка бэктеста: {diag['error']}")
    else:
        print(f"[Main]: DIAG: {diag['n_predictions']} trades, {diag['total_pnl_pct']:.2f}% PnL")

    optimize_thresholds(symbol, df_back, back_bars=80, n_trials=5)


def live_predict(symbol: str, loader: DataLoader):
    df_live = loader.load_mt5_data(symbol, TIMEFRAME, PREDICTBARS)

    live_raw = LivePredictor.predict_from_files(symbol, df_live)
    if live_raw is None:
        print("❌ Не удалось получить live‑предсказание (нет модели/HMM/данных)")
        return

    final = LivePredictor.generate_trade_decision(symbol, live_raw)
    print_final_decision(final)

def main():
    os.makedirs("optuna_models", exist_ok=True)

    loader = DataLoader()

    # 1. Если нет моделей — обучим
    train_models(SYMBOL, loader)

    # 2. Если нет thresholds — найдём через бэктест+Optuna
    backtest_and_optimize(SYMBOL, loader)

    # 3. Live‑прогноз с учётом оптимизированных порогов
    live_predict(SYMBOL, loader)


if __name__ == "__main__":
    main()







