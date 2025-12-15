import numpy as np
import optuna
import pandas as pd

from clastering.market_regime_clustering import MarketRegimeClustering
from feature_generation.feature_engineering import FeatureEngineer
from sklearn.metrics import accuracy_score
from feature_generation.target_variable import TargetCreator
from hmm_modeling.hmm_model import HMMManager
from model_training.model_train import ModelTrainer
from signal_generation.live_predictor import LivePredictor
from typing import Dict, Tuple
from utils.config_manager import load_config
from utils.visualization import plot_results


def run_pipeline(symbol: str,  df_train: pd.DataFrame, df_live: pd.DataFrame) -> Tuple['FinancialMLPipeline', Dict]:
    """
    Запуск пайплайна для ОДНОГО символа

    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    config = load_config()

    # 1. Данные
    print(f"Загрузка и подготовка данных для {symbol}...")
    df_raw = df_train
    print("\nПоследняя запись (tail(1)):")  # <-- Добавить здесь
    print(df_raw.tail(1))
    # 2. 25+ фич
    engineer = FeatureEngineer()
    df_features = engineer.generate_features(df_raw)

    # 3. ATR target
    target_creator = TargetCreator()
    df_target = target_creator.create_target(df_features, config['atr_mult'])

    # 4. HMM
    print("Обучение HMM и добавление признаков режимов рынка...")
    hmm_manager = HMMManager(config['n_hmm_states'])
    df_hmm = hmm_manager.fit_and_transform(df_target)
    hmm_path = f"optuna_models/hmm_{symbol}_v1.pkl"
    hmm_manager.save(hmm_path)

    # 5. Кластеризация режимов рынка
    print("Обучение кластеризации режимов...")
    exclude_cols = ['target', 'time', 'open', 'high', 'low', 'close', 'tick_volume']
    rc = MarketRegimeClustering(n_clusters=4, exclude_cols=exclude_cols)

    # Чистим данные ТОЛЬКО для кластеризации
    df_hmm_copy = df_hmm.copy()
    df_hmm_copy = df_hmm_copy.replace([np.inf, -np.inf], np.nan)
    df_hmm_copy = df_hmm_copy.dropna().copy().reset_index(drop=True)

    rc.fit(df_hmm_copy)
    df_hmm_copy = rc.transform(df_hmm_copy)  # добавляет 'cluster'
    stats = rc.compute_cluster_stats(df_hmm_copy)
    print("📊 Режимы рынка:")
    print(stats)

    # 🔥 ЗАМЕНИТЬ ЭТИ 4 СТРОКИ:
    # 1️⃣ TOP — максимальная доходность (long)
    top_long = stats.nlargest(2, 'winrate_long').index.tolist()
    bottom_long = stats.nsmallest(2, 'winrate_long').index.tolist()

    rc.top_long_clusters = top_long
    rc.bottom_long_clusters = bottom_long
    print(f"🔧 FIXED clusters: TOP={top_long} (winrate), BOTTOM={bottom_long} (loss)")

    rc.save(f"optuna_models/regime_{symbol}_v1.pkl")

    # 6. Features
    features = [col for col in df_hmm.columns if col not in exclude_cols]
    print(f"✅ {len(features)} фич из df.columns")
    #РАЗДЕЛЯЕМ ДАННЫЕ ДО обучения!
    train_size = int(len(df_hmm) * 0.8)
    df_train = df_hmm.iloc[:train_size]      # 1600 баров TRAIN
    df_test = df_hmm.iloc[train_size:-1]       # 399 баров TEST

    X_train, y_train = df_train[features], df_train['target']
    X_test, y_test = df_test[features], df_test['target']

    print(f"✅ Train: {len(X_train)} | Test: {len(X_test)} ")

    # 7. Обучение ТОЛЬКО на TRAIN
    print("\nЗапуск Optuna HPO...")
    trainer = ModelTrainer(config['n_trials'], config['n_ensemble'], config['n_jobs'])
    metrics = trainer.train(X_train, y_train, features)
    print("Обучение финального ансамбля на Train+Validation данных...")
    # Сохраняем модель ПОСЛЕ Optuna
    model_path = f"optuna_models/trained_{symbol}_v1.pkl"

    trainer.save_models_only(model_path, features, trainer.oos_accuracy)
    print(f"💾 Модель сохранена: {model_path} (OOS: {trainer.oos_accuracy:.1%})")


    # 8. ЧИСТЫЙ OOS тест
    print("Оценка на OOS Test наборе...")
    test_pred, _ = trainer.predict(X_test, features)

    # --- ПОДГОТОВКА LIVE ДАННЫХ
    df_raw_live = df_live
    #Генерируем признаки (FeatureEngineer обрабатывает последние бары)
    df_features_live = engineer.generate_features(df_raw_live)
    # Отделяем ТОЛЬКО последнюю строку из НОВОГО, СВЕЖЕГО DF
    live_row_fresh = df_features_live.iloc[-1]
    prev_close_for_live = df_features_live['close'].iloc[-2]

    # 9. Live сигнал (используем обученную модель и ЕДИНСТВЕННЫЙ live_row)
    predictor = LivePredictor(trainer, hmm_manager, features)
    signal = predictor.predict_live_row(live_row_fresh, prev_close_for_live)

    oos_acc = accuracy_score(y_test, test_pred)
    # используем метод print_results для красивого вывода результатов теста и live сигнала
    trainer.print_results(X_test, y_test, live_row_fresh, signal['probs_raw'], features, symbol)
    # ✅ Передаём индекс разделения Test в график!
    train_size = len(df_hmm) - len(y_test)  # Кол-во Train строк
    # plot_results(df_hmm, y_test, test_pred, symbol,
    #              full_df=df_hmm, train_end_idx=train_size)
    # Создаем pipeline объект
    pipeline = FinancialMLPipeline(trainer, hmm_manager, features, symbol)

    print(f"{symbol}: {signal['signal']} | {signal['confidence']:.1%}")


    print(f"📊 {symbol}: CV {metrics['cv_mean']:.3f} | ЧИСТЫЙ OOS {oos_acc:.3f}")

    return pipeline, {
        'signal': signal['signal'],
        'confidence': signal['confidence'],
        'position': 1 if 'BUY' in signal['signal'] else 0,
        'oos_accuracy': oos_acc
    }


class FinancialMLPipeline:
    """Хранит обученную модель для символа."""

    def __init__(self, trainer, hmm_manager, features, symbol):
        self.trainer = trainer
        self.hmm_manager = hmm_manager
        self.features = features
        self.symbol = symbol