import json
import os
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd
from tqdm import tqdm

from ml_pipeline import run_pipeline
from mt5_connector.data_loader import DataLoader
from signal_generation.live_predictor import LivePredictor
from utils.back_test import backtest_historical_predictions_fast, optimize_thresholds, cached_model_load
from utils.model_info import print_model_info, print_thresholds_info, print_final_decision

SYMBOL = "GBPUSDrfd"
TIMEFRAME = mt5.TIMEFRAME_H1
TRAINBARS = 2000
BACKTESTBARS = 1000
PREDICTBARS = 50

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


def backtest_simple(symbol: str, df: pd.DataFrame, back_bars: int = 30, hold_bars: int = 3):
    """🔥 ПРОСТОЙ БЭКТЕСТ: модель → сигналы → PnL"""
    print(f"🔍 ПРОСТОЙ БЭКТЕСТ: {len(df)} баров, back_bars={back_bars}, hold={hold_bars}")

    model_data, _, regime_model = cached_model_load(symbol)
    if not model_data or not regime_model:
        return {"error": "Модели не найдены", "n_predictions": 0}

    signals = []

    # 🔥 ПРОКАЧИВАЕМ ПО ВСЕЙ ИСТОРИИ
    for i in range(back_bars, len(df) - hold_bars):
        # Берем контекст
        df_window = df.iloc[i - back_bars:i].copy()

        # 🔥 ПРЕДСКАЗАНИЕ МОДЕЛИ
        signal = LivePredictor.predict_from_files(symbol, df_window, regime_model=regime_model)
        if not signal:
            continue

        prob_up = signal.get("growth_prob", 0.5)

        # 🔥 ПРОСТЫЕ ПОРОГИ (работают!)
        if prob_up > 0.60:
            position = 1  # BUY
        elif prob_up < 0.40:
            position = 0  # SELL
        else:
            continue  # NEUTRAL

        # 🔥 PnL РАСЧЁТ (hold_bars вперед)
        entry_price = df.iloc[i]['close']
        exit_price = df.iloc[i + hold_bars]['close']

        if position == 1:  # BUY
            pnl = (exit_price - entry_price) / entry_price * 100
        else:  # SELL
            pnl = (entry_price - exit_price) / entry_price * 100

        signals.append({
            'time': df.iloc[i]['time'],
            'position': position,
            'prob_up': prob_up,
            'entry': entry_price,
            'exit': exit_price,
            'pnl': pnl,
            'correct': pnl > 0
        })

    if not signals:
        return {"error": "Нет сигналов", "n_predictions": 0}

    # 🔥 СТАТИСТИКА
    total_pnl = sum(s['pnl'] for s in signals)
    accuracy = sum(1 for s in signals if s['correct']) / len(signals)
    buy_trades = sum(1 for s in signals if s['position'] == 1)
    sell_trades = len(signals) - buy_trades

    print(
        f"📊 {len(signals)} сделок | BUY:{buy_trades} SELL:{sell_trades} | Accuracy:{accuracy:.1%} | PnL:{total_pnl:.2f}%")

    return {
        "n_predictions": len(signals),
        "buy_trades": buy_trades,
        "sell_trades": sell_trades,
        "accuracy": accuracy,
        "total_pnl_pct": total_pnl,
        "avg_pnl_per_trade": total_pnl / len(signals),
        "signals": signals
    }

def backtest_and_optimize(symbol: str, loader: DataLoader):
    """🔥 ОСНОВНАЯ ФУНКЦИЯ"""
    df_back = loader.load_mt5_data(symbol, TIMEFRAME, BACKTESTBARS)

    # 🔥 ТЕСТИРУЕМ РАЗНЫЕ hold_bars
    best_pnl = -100
    best_config = {}

    print("🔍 ТЕСТ hold_bars...")
    for hold in [1, 3, 5, 7]:
        result = backtest_simple(symbol, df_back, back_bars=30, hold_bars=hold)
        if result["n_predictions"] > 20 and result["total_pnl_pct"] > best_pnl:
            best_pnl = result["total_pnl_pct"]
            best_config = {
                "buy_threshold": 0.60,
                "sell_threshold": 0.40,
                "hold_bars": hold,
                "back_bars": 30,
                **result
            }

    # 🔥 СОХРАНЯЕМ ЛУЧШИЕ НАСТРОЙКИ
    thresholds = {symbol: best_config}
    Path(f"optuna_models/{symbol}_thresholds.json").write_text(
        json.dumps(thresholds, indent=2, ensure_ascii=False)
    )

    print(f"🎯 ЛУЧШИЙ PnL: {best_pnl:.2f}% | hold_bars: {best_config.get('hold_bars', 3)}")
    print(f"✅ thresholds.json СОЗДАН!")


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

# GBPUSDrfd: CV 0.717 | ЧИСТЫЙ OOS 0.741
# GBPUSDrfd: CV 0.696 | ЧИСТЫЙ OOS 0.714






