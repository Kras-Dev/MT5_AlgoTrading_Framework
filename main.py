import json
import os
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd

from ml_pipeline import run_pipeline
from mt5_connector.data_loader import DataLoader
from signal_generation.live_predictor import LivePredictor
from utils.back_test import backtest_historical_predictions_fast, optimize_thresholds

SYMBOL = "#SBER"
TIMEFRAME = mt5.TIMEFRAME_H4
LOOKBACK = 2000
BACK = 40
TEST_BARS = 10

def generate_trade_decision(symbol: str, live: dict) -> dict:
    """
    Берёт сырое live-предсказание и config из Optuna,
    возвращает итоговый сигнал и позицию.
    """
    # пороги по умолчанию
    buy_th, sell_th = 0.55, 0.45

    cfg_path = f"optuna_models/{symbol}_thresholds.json"
    if Path(cfg_path).exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f).get(symbol, {})
        buy_th = cfg.get("buy_threshold", buy_th)
        sell_th = cfg.get("sell_threshold", sell_th)

    growth_prob = live["growth_prob"]
    oos_acc = live["oos_accuracy"]
    cluster = live.get("cluster", -1)

    # при желании можно добавить простой фильтр по качеству:
    if oos_acc < 0.6:
        return {**live, "signal": "NEUTRAL", "position": None,
                "buy_threshold": buy_th, "sell_threshold": sell_th}

    if growth_prob > buy_th:
        signal = "🟢 BUY"
        position = 1
    elif growth_prob < sell_th:
        signal = "🔴 SELL"
        position = 0
    else:
        signal = "NEUTRAL"
        position = None

    return {
        **live,
        "signal": signal,
        "position": position,
        "buy_threshold": buy_th,
        "sell_threshold": sell_th,
    }


def main():
    os.makedirs("optuna_models", exist_ok=True)

    loader = DataLoader()
    df_raw = loader.load_mt5_data(SYMBOL, TIMEFRAME, LOOKBACK)
    df_live = loader.load_mt5_data(SYMBOL, TIMEFRAME, BACK)

    live_raw = LivePredictor.fast_live_predict(SYMBOL, df_live)

    if live_raw is None:
        _, live_raw = run_pipeline(SYMBOL, df_raw, df_live)
        # run_pipeline должен вернуть сырое предсказание в таком же формате

    final = generate_trade_decision(SYMBOL, live_raw)

    print(
        f"🕒 {final['time']} | close={final['close']:.5f}\n"
        f"growth_prob={final['growth_prob']:.3f}, OOS={final['oos_accuracy']:.1%}\n"
        f"Пороги: buy={final['buy_threshold']:.3f}, sell={final['sell_threshold']:.3f}\n"
        f"ИТОГ: {final['signal']} (position={final['position']})"
    )


def back_test():
    loader = DataLoader()
    df_test = loader.load_mt5_data(SYMBOL, TIMEFRAME, 400)
    start_time = df_test.iloc[0]["time"]
    end_time = df_test.iloc[-1]["time"]
    print(f"🕒 Период бэктеста: {start_time} → {end_time}")
    # диагностический прогон, как ты уже делал
    test_res = backtest_historical_predictions_fast(
        SYMBOL, df_test, back_bars=80, max_predictions=80,
        buy_threshold=0.55, sell_threshold=0.45,
    )
    print("DIAG:", test_res["n_predictions"], "trades,", f"{test_res['total_pnl_pct']:.2f}% PnL")

    # а потом — оптимизация
    optimize_thresholds(SYMBOL, df_test, back_bars=80, n_trials=5)

if __name__ == "__main__":
   main()
   back_test()







