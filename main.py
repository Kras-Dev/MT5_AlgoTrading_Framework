import os

import MetaTrader5 as mt5
from ml_pipeline import run_pipeline
from mt5_connector.data_loader import DataLoader
from signal_generation.live_predictor import LivePredictor
from utils.back_test import backtest_historical_predictions

SYMBOL = "GBPUSDrfd"
TIMEFRAME = mt5.TIMEFRAME_H4
LOOKBACK = 2000
BACK = 40
TEST_BARS = 10

def main():
    os.makedirs("optuna_models", exist_ok=True)

    loader = DataLoader()
    df_raw = loader.load_mt5_data(SYMBOL, TIMEFRAME, LOOKBACK)
    df_live = loader.load_mt5_data(SYMBOL, TIMEFRAME, BACK)

    signal = LivePredictor.fast_live_predict(SYMBOL, df_live)

    # 2. Если не получилось — полное обучение
    if signal is None:
        print("🔄 Мгновенный прогноз невозможен → полное обучение")
        pipeline, signal = run_pipeline(SYMBOL, df_raw, df_live)
    else:

        print(f"🟢 LIVE: {signal['signal']} ({signal['confidence']:.1%}) "
              f"на {signal['time']} | close={signal['close']:.5f} | OOS={signal['oos_accuracy']:.1%}")

def back_test():
    loader = DataLoader()
    df_test_data = loader.load_mt5_data(SYMBOL, TIMEFRAME, 600)
    results = backtest_historical_predictions(SYMBOL, df_test_data, 200)

    print(f"\n📊 РЕЗУЛЬТАТЫ БЭКТЕСТА:")
    print(f"✅ Точность: {results['accuracy']:.1%} ({int(results['accuracy'] * results['n_predictions'])}/{results['n_predictions']})")
    print(f"📈 Суммарная доходность: {results['total_pnl_pct']:.2f}%")
    print(f"🎯 BUY: {results['buy_trades']} | SELL: {results['sell_trades']}")

    # Детали по сигналам
    for signal in results['signals']:
        status = "✅" if signal['correct'] else "❌"
        print(f"{status} {signal['predicted_time']}: {signal['signal']} "
              f"({signal['confidence']:.1%}) → {signal['return_pct']:+.2f}% "
              f"[cluster={signal.get('cluster', '?')}]")


if __name__ == "__main__":
   main()
   back_test()



