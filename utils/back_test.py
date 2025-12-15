from typing import Dict
import numpy as np
import pandas as pd
from pathlib import Path

from hmm_modeling.hmm_model import HMMManager
from signal_generation.live_predictor import LivePredictor
from clastering.market_regime_clustering import MarketRegimeClustering


def backtest_historical_predictions(
        symbol: str,
        df_test: pd.DataFrame,
        back_bars: int = 40,
        max_predictions: int = None
) -> Dict[str, any]:
    print(f"🧪 Бэктест на {len(df_test)} барах, окно={back_bars}")

    # Максимум возможных
    max_possible = len(df_test) - back_bars - 1
    if max_predictions is None:
        max_predictions = max_possible
    else:
        max_predictions = min(max_predictions, max_possible)

    if max_predictions <= 0:
        return {"error": "Недостаточно данных"}

    print(f"📊 Максимум прогнозов: {max_predictions}")

    # Модели ОДИН РАЗ
    model_data = LivePredictor.load_model(symbol)
    if not model_data:
        print(f"❌ Для бэктеста {symbol} нужна обученная модель!")
        return {"error": "Модель не найдена, сначала запусти обучение"}

    hmm_path = f"optuna_models/hmm_{symbol}_v1.pkl"
    if not Path(hmm_path).exists():
        return {"error": f"HMM не найден: {hmm_path}"}

    hmm_manager = HMMManager.load(hmm_path)

    regime_path = f"optuna_models/regime_{symbol}_v1.pkl"
    regime_model = None
    if Path(regime_path).exists():
        regime_model = MarketRegimeClustering.load(regime_path)

    historical_signals = []

    def trade_return(position: int, entry: float, exit_price: float) -> float:
        if position == 1:  # BUY
            return (exit_price - entry) / entry * 100
        return (entry - exit_price) / entry * 100  # SELL

    # 🔥 ВСЕ прогнозы
    for i in range(max_predictions):
        predict_idx = back_bars + i
        if predict_idx + 1 >= len(df_test):
            break

        window_start = max(0, predict_idx - back_bars)
        df_window = df_test.iloc[window_start:predict_idx].copy()

        signal = LivePredictor.fast_live_predict(symbol, df_window, regime_model=regime_model)

        if signal and regime_model:
            cluster = signal.get('cluster', -1)
            pred_prob_growth = signal.get('growth_prob', 0.5)
            oos_acc = signal.get('oos_accuracy', 0.65)

            # 🔥 ФИНАЛЬНЫЕ ПОРОГИ
            buy_threshold = 0.50 if oos_acc > 0.73 else 0.52 if oos_acc > 0.70 else 0.50

            top_clusters = regime_model.top_long_clusters
            bottom_clusters = regime_model.bottom_long_clusters

            if cluster in top_clusters and pred_prob_growth > buy_threshold:
                signal['position'] = 1
            elif cluster in bottom_clusters:
                signal['position'] = 0
            else:
                signal = None

            if signal:
                signal['signal'] = '🟢 BUY' if signal['position'] == 1 else '🔴 SELL'

            print(
                f"🔍 DEBUG cluster={cluster} pred={pred_prob_growth:.1f} thresh={buy_threshold:.2f} → {signal['signal'] if signal else 'SKIP'}")
        if signal:
            entry_price = df_test.iloc[predict_idx]['close']
            exit_price = df_test.iloc[predict_idx + 1]['close']
            predicted_time = df_test.iloc[predict_idx]['time']

            # ✅ 1. СНАЧАЛА считаем
            return_pct = trade_return(signal['position'], entry_price, exit_price)
            is_correct = return_pct > 0

            # ✅ 2. ПОТОМ обновляем
            signal.update({
                'predicted_time': predicted_time,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'return_pct': return_pct,
                'correct': is_correct
            })
            historical_signals.append(signal)

    # 🔥 СТАТИСТИКА ПОСЛЕ ВСЕХ прогнозов
    n_signals = len(historical_signals)
    if n_signals == 0:
        return {"error": "Нет прогнозов"}

    profitable = [s for s in historical_signals if s['return_pct'] > 0]

    # 👇 ДОБАВЛЯЕМ статистику по кластерам
    cluster_stats = {}
    if regime_model:
        for signal in historical_signals:
            cluster = signal.get('cluster', 'unknown')
            cluster_stats[cluster] = cluster_stats.get(cluster, {'n': 0, 'pnl': 0, 'wins': 0})
            cluster_stats[cluster]['n'] += 1
            cluster_stats[cluster]['pnl'] += signal['return_pct']
            if signal['return_pct'] > 0:
                cluster_stats[cluster]['wins'] += 1

    return {
        'n_predictions': n_signals,
        'accuracy': len(profitable) / n_signals,
        'total_pnl_pct': sum(s['return_pct'] for s in historical_signals),
        'win_rate': len(profitable) / n_signals,
        'avg_win': np.mean([s['return_pct'] for s in profitable]) if profitable else 0,
        'avg_loss': np.mean([s['return_pct'] for s in historical_signals if s['return_pct'] <= 0]) or 0,
        'buy_trades': sum(1 for s in historical_signals if s['position'] == 1),
        'sell_trades': sum(1 for s in historical_signals if s['position'] == 0),
        'cluster_stats': cluster_stats,  # 👈 НОВОЕ
        'summary': {
            'correct': len(profitable),
            'total': n_signals
        },
        'signals': historical_signals
    }
