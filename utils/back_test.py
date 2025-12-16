import json
import optuna
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any
from functools import lru_cache
from tqdm import trange
from signal_generation.live_predictor import LivePredictor
from hmm_modeling.hmm_model import HMMManager
from clastering.market_regime_clustering import MarketRegimeClustering
from utils.config_manager import load_config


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
        cluster_buy_adjustments: dict = None,
        cluster_sell_adjustments: dict = None,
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

        df_window = df_test.iloc[predict_idx - back_bars:predict_idx]

        signal = LivePredictor.predict_from_files(symbol, df_window, regime_model=regime_model)
        if not signal:
            continue
        if signal.get("confidence", 0) < 0.7:  # Только 70%+ уверенности
            continue

        prob = signal.get("growth_prob", 0.5)
        cluster = signal.get("cluster", -1)

        # 🔥 ЭФФЕКТИВНЫЕ ПОРОГИ ПО КЛАСТЕРУ (убран confidence фильтр!)
        eff_buy_th = buy_threshold
        eff_sell_th = sell_threshold
        if cluster_buy_adjustments and cluster in cluster_buy_adjustments:
            eff_buy_th += cluster_buy_adjustments[cluster]
        if cluster_sell_adjustments and cluster in cluster_sell_adjustments:
            eff_sell_th += cluster_sell_adjustments[cluster]

        # Решение по эффективным порогам
        if prob > eff_buy_th:
            position = 1
            sig_text = "BUY"
        elif prob < eff_sell_th:
            position = 0
            sig_text = "SELL"
        else:
            continue

        entry = df_test.iloc[predict_idx]["close"]
        HOLD_BARS = 5
        exit_idx = min(predict_idx + HOLD_BARS, len(df_test) - 1)
        exit_ = df_test.iloc[exit_idx]["close"]
        # exit_ = df_test.iloc[predict_idx + 1]["close"]
        ret = trade_return(position, entry, exit_)

        historical_signals.append({
            "position": position,
            "signal": sig_text,
            "predicted_time": df_test.iloc[predict_idx]["time"],
            "return_pct": ret,
            "correct": ret > 0,
            "confidence": signal.get("confidence", 0.5),
            "cluster": cluster,
        })

    if not historical_signals:
        return {"error": "Нет сигналов"}

    n = len(historical_signals)
    profitable = [s for s in historical_signals if s["return_pct"] > 0]

    return {
        "n_predictions": n,
        "accuracy": len(profitable) / n,
        "total_pnl_pct": sum(s["return_pct"] for s in historical_signals),
        "avg_profit_per_trade": sum(s["return_pct"] for s in historical_signals) / n,
        "buy_trades": sum(1 for s in historical_signals if s["position"] == 1),
        "sell_trades": sum(1 for s in historical_signals if s["position"] == 0),
        "signals": historical_signals,
    }


def objective(trial: optuna.Trial, symbol: str, df_test: pd.DataFrame, back_bars: int) -> float:
    # 🔥 РАВНЫЕ ПОРОГИ (50/50 BUY/SELL)
    buy_threshold = trial.suggest_float("buy_threshold", 0.55, 0.70, step=0.01)  # ↑
    sell_threshold = trial.suggest_float("sell_threshold", 0.30, 0.45, step=0.01)  # ↓

    # 🔥 КЛАСТЕРЫ
    cluster_buy_adj = {i: trial.suggest_float(f"buy_adj_{i}", -0.15, 0.15, step=0.01) for i in range(4)}
    cluster_sell_adj = {i: trial.suggest_float(f"sell_adj_{i}", -0.15, 0.15, step=0.01) for i in range(4)}

    res = backtest_historical_predictions_fast(
        symbol=symbol, df_test=df_test, back_bars=back_bars, max_predictions=500,  # ↑500!
        buy_threshold=buy_threshold, sell_threshold=sell_threshold,
        cluster_buy_adjustments=cluster_buy_adj, cluster_sell_adjustments=cluster_sell_adj
    )

    if "error" in res or res["n_predictions"] < 50:  # ↑50!
        return -50.0  # Мягкий штраф!

    # 🔥 МЯГКИЙ ШТРАФ за дисбаланс
    balance_ratio = abs(res["buy_trades"] - res["sell_trades"]) / res["n_predictions"]
    penalty = balance_ratio * 20  # -2 до -20% (мягко!)

    return res["total_pnl_pct"] - penalty  # Без *10!


def optimize_thresholds(symbol: str, df_test: pd.DataFrame, back_bars: int = 200, n_trials: int = 50):
    print(f"\n🚀 OPTUNA: {n_trials} trials (параллельно!), back_bars={back_bars}")
    config = load_config()
    start_time = df_test.iloc[0]["time"]
    end_time = df_test.iloc[-1]["time"]
    print(f"[BACKTEST]:🕒 Период бэктеста: {start_time} → {end_time}")

    # 🔥 ПАРАЛЛЕЛЬНО как в XGBoost! CPU 90%→30%
    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    )

    study.optimize(
        lambda trial: objective(trial, symbol, df_test, back_bars),
        n_trials=n_trials,
        n_jobs=config["n_jobs"],
        show_progress_bar=True,
        catch=(Exception,)
    )

    best = study.best_params
    best_score = study.best_value

    print("\n🔥 ЛУЧШИЕ ПОРОГИ:")
    print(f"   buy_threshold:  {best['buy_threshold']:.3f}")
    print(f"   sell_threshold: {best['sell_threshold']:.3f}")
    print(f"   score:          {best_score:.4f}")

    # 🔥 Извлекаем кластерные аджасты
    cluster_buy_adj = {i: best[f"buy_adj_{i}"] for i in range(4)}
    cluster_sell_adj = {i: best[f"sell_adj_{i}"] for i in range(4)}

    print("\n🔥 КЛАСТЕРНЫЕ АДЖАСТЫ:")
    for i in range(4):
        print(f"   cluster {i}: BUY={cluster_buy_adj[i]:+.3f}, SELL={cluster_sell_adj[i]:+.3f}")

    final_res = backtest_historical_predictions_fast(
        symbol=symbol,
        df_test=df_test,
        back_bars=back_bars,
        max_predictions=120,
        buy_threshold=best["buy_threshold"],
        sell_threshold=best["sell_threshold"],
        cluster_buy_adjustments=cluster_buy_adj,
        cluster_sell_adjustments=cluster_sell_adj,
    )

    if "error" in final_res:
        print("❌ финальный бэктест: нет сигналов, json не сохраняем")
        return

    print("\n📊 ФИНАЛЬНЫЙ БЭКТЕСТ:")
    print(f"✅ Точность: {final_res['accuracy']:.1%}")
    print(f"📈 PnL:      {final_res['total_pnl_pct']:.2f}%")
    print(f"🎯 BUY: {final_res['buy_trades']} | SELL: {final_res['sell_trades']}")
    print(f"💰 Avg profit/trade: {final_res['avg_profit_per_trade']:.3f}%")

    cfg = {
        symbol: {
            **best,  # ← СОХРАНИТ ВСЕ параметры Optuna!
            "expected_pnl": float(final_res["total_pnl_pct"]),
            "best_score": float(best_score),
            "n_trials": n_trials,
            "back_bars": back_bars,
            "n_bars": len(df_test),
            "period_start": str(start_time),
            "period_end": str(end_time),
            "accuracy": final_res["accuracy"],
            "buy_trades": final_res["buy_trades"],
            "sell_trades": final_res["sell_trades"],
            "n_predictions": final_res["n_predictions"],
        }
    }

    path = f"optuna_models/{symbol}_thresholds.json"
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(f"💾 сохранено: {path}")
