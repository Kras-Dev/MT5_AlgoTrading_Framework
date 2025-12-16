import json
from pathlib import Path

import joblib


def print_model_info(symbol: str):
    model_path = Path(f"optuna_models/trained_{symbol}_v1.pkl")
    regime_path = Path(f"optuna_models/regime_{symbol}_v1.pkl")

    if not model_path.exists():
        print(f"[Model]: ❌ Файл модели не найден: {model_path}")
        return

    data = joblib.load(model_path)
    oos = float(data.get("oos_accuracy", 0.0))
    n_features = data.get("n_features", len(data.get("feature_names", [])))
    train_date = data.get("train_date", "N/A")

    print(f"[Model]: символ={symbol}")
    print(f"[Model]: OOS accuracy = {oos:.1%}")
    print(f"[Model]: n_features = {n_features}")
    print(f"[Model]: train_date = {train_date}")

    if regime_path.exists():
        print(f"[Model]: режимы рынка: {regime_path.name}")
    else:
        print("[Model]: режимы рынка не найдены")

def print_thresholds_info(symbol: str):
    path = Path(f"optuna_models/{symbol}_thresholds.json")
    if not path.exists():
        print(f"[Thresholds]: ❌ Файл порогов не найден: {path}")
        return

    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f).get(symbol, {})

    buy_th = cfg.get("buy_threshold")
    sell_th = cfg.get("sell_threshold")
    pnl = cfg.get("expected_pnl")
    best_score = cfg.get("best_score")
    n_trials = cfg.get("n_trials")
    period_start = cfg.get("period_start")
    period_end = cfg.get("period_end")
    n_bars = cfg.get("n_bars")
    acc = cfg.get("accuracy")
    n_pred = cfg.get("n_predictions")
    buy_tr = cfg.get("buy_trades")
    sell_tr = cfg.get("sell_trades")

    print(f"[Thresholds]: buy={buy_th:.3f}, sell={sell_th:.3f}")
    print(f"[Thresholds]: expected PnL = {pnl:.2f}% (score={best_score:.4f})")
    print(f"[Thresholds]: период бэктеста: {period_start} → {period_end} "
          f"({n_bars} баров, trials={n_trials})")
    print(f"[Thresholds]: сделок: {n_pred} "
          f"(BUY={buy_tr}, SELL={sell_tr}), точность={acc:.1%}")

def print_final_decision(final: dict):
    time = final["time"]
    close = final["close"]
    p_up = final["growth_prob"]
    p_down = 1.0 - p_up
    oos = final["oos_accuracy"]
    buy_th = final["buy_threshold"]
    sell_th = final["sell_threshold"]
    signal = final["signal"]
    pos = final["position"]

    print(f"🕒 Время: {time} | Цена закрытия: {close:.5f}")
    print(f"📊 Вероятность роста модели: {p_up:.3f} "
          f"(ожидаем падение с вероятностью {p_down:.3f}, "
          f"OOS качества модели: {oos:.1%})")
    print(f"⚙️ Порог BUY={buy_th:.3f}, порог SELL={sell_th:.3f}")

    if signal == "🟢 BUY":
        reason = f"так как prob_up={p_up:.3f} > BUY-порога {buy_th:.3f}"
    elif signal == "🔴 SELL":
        reason = f"так как prob_up={p_up:.3f} < SELL-порога {sell_th:.3f} " \
                 f"(prob_down≈{p_down:.3f})"
    else:
        reason = (f"так как prob_up={p_up:.3f} находится между "
                  f"{sell_th:.3f} и {buy_th:.3f}")

    # опционально: короткая ссылка на исторический PnL
    # сюда можно подставить expected_pnl, если ты передашь его в final
    expected_pnl = final.get("expected_pnl")
    if expected_pnl is not None:
        reason += f"; стратегия по истории даёт ≈{expected_pnl:.2f}% PnL"

    print(f"🎯 ИТОГОВЫЙ СИГНАЛ: {signal} (position={pos}), {reason}")