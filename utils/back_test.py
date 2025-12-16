import json
import optuna
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any
from functools import lru_cache

from signal_generation.live_predictor import LivePredictor
from hmm_modeling.hmm_model import HMMManager
from clastering.market_regime_clustering import MarketRegimeClustering


@lru_cache(maxsize=100)
def cached_model_load(symbol: str):
    """🔥 КЭШ МОДЕЛЕЙ - 1 загрузка!"""
    model_data = LivePredictor.load_model(symbol)
    hmm_path = f"optuna_models/hmm_{symbol}_v1.pkl"
    regime_path = f"optuna_models/regime_{symbol}_v1.pkl"

    hmm_manager = HMMManager.load(hmm_path) if Path(hmm_path).exists() else None
    regime_model = MarketRegimeClustering.load(regime_path) if Path(regime_path).exists() else None

    return model_data, hmm_manager, regime_model


def backtest_historical_predictions_fast(
    symbol: str,
    df_test: pd.DataFrame,
    back_bars: int = 80,
    max_predictions: int = 80,
    buy_threshold: float = 0.55,
    sell_threshold: float = 0.45,
) -> Dict[str, Any]:
    model_data, _, regime_model = cached_model_load(symbol)
    if not model_data or not regime_model:
        return {"error": "Модели не найдены"}

    historical_signals = []

    def trade_return(position: int, entry: float, exit_price: float) -> float:
        return (exit_price - entry) / entry * 100 if position == 1 else (entry - exit_price) / entry * 100

    max_possible = len(df_test) - back_bars - 1
    max_predictions = min(max_predictions, max_possible)

    for i in range(max_predictions):
        predict_idx = back_bars + i
        if predict_idx + 1 >= len(df_test):
            break

        df_window = df_test.iloc[predict_idx-back_bars:predict_idx]

        signal = LivePredictor.fast_live_predict(symbol, df_window, regime_model=regime_model)
        if not signal:
            continue

        prob = signal.get("growth_prob", 0.5)

        if prob > buy_threshold:
            position = 1
            sig_text = "BUY"
        elif prob < sell_threshold:
            position = 0
            sig_text = "SELL"
        else:
            continue

        entry = df_test.iloc[predict_idx]["close"]
        exit_ = df_test.iloc[predict_idx + 1]["close"]
        ret = trade_return(position, entry, exit_)

        historical_signals.append({
            "position": position,
            "signal": sig_text,
            "predicted_time": df_test.iloc[predict_idx]["time"],
            "return_pct": ret,
            "correct": ret > 0,
        })

    if not historical_signals:
        return {"error": "Нет сигналов"}

    n = len(historical_signals)
    profitable = [s for s in historical_signals if s["return_pct"] > 0]

    return {
        "n_predictions": n,
        "accuracy": len(profitable) / n,
        "total_pnl_pct": sum(s["return_pct"] for s in historical_signals),
        "buy_trades": sum(1 for s in historical_signals if s["position"] == 1),
        "sell_trades": sum(1 for s in historical_signals if s["position"] == 0),
        "signals": historical_signals,
    }

def backtest_historical_predictions_with_thresholds(symbol, df_test, back_bars, buy_threshold, sell_threshold):
    """🔥 Обёртка для Optuna"""
    return backtest_historical_predictions_fast(symbol, df_test, back_bars,
                                                buy_threshold=buy_threshold,
                                                sell_threshold=sell_threshold)


def objective(trial: optuna.Trial, symbol: str, df_test: pd.DataFrame, back_bars: int) -> float:
    buy_threshold = trial.suggest_float("buy_threshold", 0.50, 0.65, step=0.01)
    sell_threshold = trial.suggest_float("sell_threshold", 0.35, 0.50, step=0.01)

    res = backtest_historical_predictions_fast(
        symbol,
        df_test,
        back_bars=back_bars,
        max_predictions=80,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
    )

    if "error" in res:
        # нет сигналов — просто плохой трейл
        return -100.0

    n = res["n_predictions"]
    if n < 10:
        # слишком мало сделок — тоже считаем плохим вариантом
        return -50.0

    pnl = res["total_pnl_pct"]
    acc = res["accuracy"]
    balance = 1 - abs(res["buy_trades"] - res["sell_trades"]) / n

    # простая метрика: прибыль * точность * баланс
    return float(pnl) * float(acc) * float(balance)


def optimize_thresholds(symbol: str, df_test: pd.DataFrame, back_bars: int = 80, n_trials: int = 10):
    print(f"\n🚀 OPTUNA: {n_trials} trials, back_bars={back_bars}")
    start_time = df_test.iloc[0]["time"]
    end_time = df_test.iloc[-1]["time"]
    print(f"[BACKTEST]:🕒 Период бэктеста: {start_time} → {end_time}")
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda t: objective(t, symbol, df_test, back_bars), n_trials=n_trials)

    best = study.best_params
    best_score = study.best_value

    print("\n🔥 ЛУЧШИЕ ПОРОГИ:")
    print(f"   buy_threshold:  {best['buy_threshold']:.3f}")
    print(f"   sell_threshold: {best['sell_threshold']:.3f}")
    print(f"   score:          {best_score:.4f}")

    final_res = backtest_historical_predictions_fast(
        symbol,
        df_test,
        back_bars=back_bars,
        max_predictions=80,
        buy_threshold=best["buy_threshold"],
        sell_threshold=best["sell_threshold"],
    )

    if "error" in final_res:
        print("❌ финальный бэктест: нет сигналов, json не сохраняем")
        return

    print("\n📊 ФИНАЛЬНЫЙ БЭКТЕСТ:")
    print(f"✅ Точность: {final_res['accuracy']:.1%}")
    print(f"📈 PnL:      {final_res['total_pnl_pct']:.2f}%")
    print(f"🎯 BUY: {final_res['buy_trades']} | SELL: {final_res['sell_trades']}")

    cfg = {
        symbol: {
            "buy_threshold": float(best["buy_threshold"]),
            "sell_threshold": float(best["sell_threshold"]),
            "expected_pnl": float(final_res["total_pnl_pct"]),
            "best_score": float(best_score),
            "n_trials": n_trials,
            "back_bars": back_bars,
            "n_bars": len(df_test),
            "period_start": str(start_time),
            "period_end": str(end_time),
        }
    }

    path = f"optuna_models/{symbol}_thresholds.json"
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(f"💾 сохранено: {path}")