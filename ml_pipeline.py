import numpy as np
import optuna
import pandas as pd

from clastering.market_regime_clustering import MarketRegimeClustering
from feature_generation.feature_engineering import FeatureEngineer
from feature_generation.target_variable import TargetCreator
from hmm_modeling.hmm_model import HMMManager
from model_training.model_train import ModelTrainer
from utils.config_manager import load_config
from sklearn.metrics import accuracy_score


def run_pipeline(symbol: str, df_train: pd.DataFrame) -> None:
    """
    ОФФЛАЙН-пайплайн для одного символа:
    генерирует фичи, обучает HMM, обучает кластеризацию режимов и модель,
    обучает ансамбль моделей
   сохраняет три артефакта в optuna_models/: hmm_{symbol}_v1.pkl, regime_{symbol}_v1.pkl
    trained_{symbol}_v1.pkl (модели + список фич + OOS).
    Никаких live‑сигналов, никаких threshold’ов, никаких сделок.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    config = load_config()

    # 1. Данные
    print(f"Загрузка и подготовка данных для {symbol}...")
    df_raw = df_train
    print("\nПоследняя запись (tail(1)):")
    print(df_raw.tail(1))

    # 2. Фичи
    engineer = FeatureEngineer()
    df_features = engineer.generate_features(df_raw)

    # 3. Целевая переменная
    target_creator = TargetCreator()
    df_target = target_creator.create_target(df_features, config["atr_mult"])

    # 4. HMM
    print("Обучение HMM и добавление признаков режимов рынка...")
    hmm_manager = HMMManager(config["n_hmm_states"])
    df_hmm = hmm_manager.fit_and_transform(df_target)
    hmm_path = f"optuna_models/hmm_{symbol}_v1.pkl"
    hmm_manager.save(hmm_path)

    # 5. Кластеризация режимов рынка
    print("Обучение кластеризации режимов...")
    exclude_cols = ["target", "time", "open", "high", "low", "close", "tick_volume"]
    rc = MarketRegimeClustering(n_clusters=4, exclude_cols=exclude_cols)

    df_hmm_copy = df_hmm.copy()
    df_hmm_copy = df_hmm_copy.replace([np.inf, -np.inf], np.nan)
    df_hmm_copy = df_hmm_copy.dropna().copy().reset_index(drop=True)

    rc.fit(df_hmm_copy)
    df_hmm_copy = rc.transform(df_hmm_copy)  # добавляет 'cluster'
    stats = rc.compute_cluster_stats(df_hmm_copy)
    print("📊 Режимы рынка:")
    print(stats)

    top_long = stats.nlargest(2, "winrate_long").index.tolist()
    bottom_long = stats.nsmallest(2, "winrate_long").index.tolist()
    rc.top_long_clusters = top_long
    rc.bottom_long_clusters = bottom_long
    print(f"🔧 FIXED clusters: TOP={top_long} (winrate), BOTTOM={bottom_long} (loss)")

    rc.save(f"optuna_models/regime_{symbol}_v1.pkl")

    # 6. Фичи для модели
    features = [col for col in df_hmm.columns if col not in exclude_cols]
    print(f"✅ {len(features)} фич из df.columns")

    train_size = int(len(df_hmm) * 0.8)
    df_train_part = df_hmm.iloc[:train_size]
    df_test_part = df_hmm.iloc[train_size:-1]

    X_train, y_train = df_train_part[features], df_train_part["target"]
    X_test, y_test = df_test_part[features], df_test_part["target"]

    print(f"✅ Train: {len(X_train)} | Test: {len(X_test)}")

    # 7. Обучение модели
    print("\nЗапуск Optuna HPO...")
    trainer = ModelTrainer(config["n_trials"], config["n_ensemble"], config["n_jobs"])
    metrics = trainer.train(X_train, y_train, features)

    print("Обучение финального ансамбля на Train+Validation данных...")
    model_path = f"optuna_models/trained_{symbol}_v1.pkl"
    trainer.save_models_only(model_path, features, trainer.oos_accuracy)
    print(f"💾 Модель сохранена: {model_path} (OOS: {trainer.oos_accuracy:.1%})")

    # 8. Чистый OOS-тест (для логов)
    print("Оценка на OOS Test наборе...")
    test_pred, _ = trainer.predict(X_test, features)

    oos_acc = accuracy_score(y_test, test_pred)

    print(f"📊 {symbol}: CV {metrics['cv_mean']:.3f} | ЧИСТЫЙ OOS {oos_acc:.3f}")
    feat_imp = trainer.get_feature_importance(features)
    print("Feature Ensimble: ")
    for i, (f, imp) in enumerate(feat_imp, 1):  #
        print(f"{i:2d}. {f:<25} {imp:>6.4f}")


