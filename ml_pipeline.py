import optuna

from mt5_connector.data_loader import DataLoader
from feature_generation.feature_engineering import FeatureEngineer
from sklearn.metrics import accuracy_score
from feature_generation.target_variable import TargetCreator
from hmm_modeling.hmm_model import HMMManager
from model_training.model_train import ModelTrainer
from signal_generation.live_predictor import LivePredictor
from typing import Dict, Tuple
from utils.config_manager import load_config
from utils.visualization import plot_results


def run_pipeline(symbol: str, timeframe: int, lookback_bars: int) -> Tuple['FinancialMLPipeline', Dict]:
    """
    Запуск пайплайна для ОДНОГО символа

    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    config = load_config()

    # 1. Данные
    print(f"Загрузка и подготовка данных для {symbol}...")
    loader = DataLoader()
    df_raw = loader.load_mt5_data(symbol, timeframe, lookback_bars)
    print("\nПоследняя запись (tail(1)):")  # <-- Добавить здесь
    print(df_raw.tail(1))
    #СОХРАНЯЕМ ПОСЛЕДНЮЮ СТРОКУ ОТДЕЛЬНО!
    last_raw_row = df_raw.iloc[-1].copy()
    print(f"🔍 Сохранена последняя сырая: {last_raw_row['time']}")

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

    # 5. Features
    exclude_cols = ['target', 'time', 'open', 'high', 'low', 'close', 'tick_volume']
    features = [col for col in df_hmm.columns if col not in exclude_cols]

    print(f"✅ {len(features)} фич из df.columns")
    #РАЗДЕЛЯЕМ ДАННЫЕ ДО обучения!
    train_size = int(len(df_hmm) * 0.8)
    df_train = df_hmm.iloc[:train_size]      # 1600 баров TRAIN
    df_test = df_hmm.iloc[train_size:-1]       # 399 баров TEST

    X_train, y_train = df_train[features], df_train['target']
    X_test, y_test = df_test[features], df_test['target']

    print(f"✅ Train: {len(X_train)} | Test: {len(X_test)} ")

    # 6. Обучение ТОЛЬКО на TRAIN
    print("\nЗапуск Optuna HPO...")
    trainer = ModelTrainer(config['n_trials'], config['n_ensemble'], config['n_jobs'])
    metrics = trainer.train(X_train, y_train, features)
    print("Обучение финального ансамбля на Train+Validation данных...")
    # Сохраняем модель ПОСЛЕ Optuna
    model_path = f"optuna_models/trained_{symbol}_v1.pkl"

    trainer.save_models_only(model_path, features, trainer.oos_accuracy)
    print(f"💾 Модель сохранена: {model_path} (OOS: {trainer.oos_accuracy:.1%})")


    # 7. ЧИСТЫЙ OOS тест
    print("Оценка на OOS Test наборе...")
    test_pred, _ = trainer.predict(X_test, features)

    # --- ПОДГОТОВКА LIVE ДАННЫХ
    df_raw_live = loader.load_mt5_data(symbol, timeframe, 40)
    #Генерируем признаки (FeatureEngineer обрабатывает последние бары)
    df_features_live = engineer.generate_features(df_raw_live)
    # Отделяем ТОЛЬКО последнюю строку из НОВОГО, СВЕЖЕГО DF
    live_row_fresh = df_features_live.iloc[-1]
    prev_close_for_live = df_features_live['close'].iloc[-2]

    # 8. Live сигнал (используем обученную модель и ЕДИНСТВЕННЫЙ live_row)
    predictor = LivePredictor(trainer, hmm_manager, features)
    signal = predictor.predict_live_row(live_row_fresh, prev_close_for_live)

    oos_acc = accuracy_score(y_test, test_pred)
    # используем метод print_results для красивого вывода результатов теста и live сигнала
    trainer.print_results(X_test, y_test, live_row_fresh, signal['probs_raw'], features, symbol)
    # ✅ Передаём индекс разделения Test в график!
    train_size = len(df_hmm) - len(y_test)  # Кол-во Train строк
    plot_results(df_hmm, y_test, test_pred, symbol,
                 full_df=df_hmm, train_end_idx=train_size)
    # Создаем pipeline объект
    pipeline = FinancialMLPipeline(trainer, hmm_manager, features, symbol)

    print(f"{symbol}: {signal['signal']} | {signal['confidence']:.1%}")


    print(f"📊 {symbol}: CV {metrics['cv_mean']:.3f} | ЧИСТЫЙ OOS {oos_acc:.3f}")

    # Формат для твоего цикла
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