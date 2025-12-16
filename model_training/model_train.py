import os
from pathlib import Path

import xgboost as xgb
import optuna
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score, classification_report
from typing import List, Dict
from tqdm import tqdm
import joblib

class ModelTrainer:
    """TimeSeriesSplit + Optuna + Ensemble 5x (гибрид)."""

    def __init__(self, n_trials: int=100, n_ensemble: int=5, n_jobs: int=2):
        self.n_trials = n_trials
        self.n_ensemble = n_ensemble
        self.n_jobs = n_jobs
        self.models = []
        self.scalers = []
        self.best_params = {}
        self.feature_importance = {}
        self.oos_accuracy = 0.0

    def _xgb_objective(self, trial: optuna.Trial, X_train: pd.DataFrame,
                       X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series,
                       features: List[str]) -> float:
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 400),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
            'max_depth': trial.suggest_int('max_depth', 3, 8),
            'subsample': trial.suggest_float('subsample', 0.7, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 0.5),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 0.5),
            'random_state': 42,
            'eval_metric': 'logloss'
        }
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train[features])
        X_test_scaled = scaler.transform(X_test[features])

        model = xgb.XGBClassifier(**params, n_jobs=self.n_jobs, tree_method='hist')
        model.fit(X_train_scaled, y_train)
        return accuracy_score(y_test, model.predict(X_test_scaled))

    def train(self, X: pd.DataFrame, y: pd.Series, features: List[str]) -> Dict:
        tscv = TimeSeriesSplit(n_splits=3)
        cv_scores = []
        best_params_list = []

        splits = list(tscv.split(X))
        # for train_idx, test_idx in tscv.split(X):
        for i, (train_idx, test_idx) in enumerate(tqdm(splits, desc="CV folds")):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            study = optuna.create_study(direction='maximize')
            study.optimize(lambda trial: self._xgb_objective(trial, X_train, X_test,
                                                             y_train, y_test, features),
                           n_trials=self.n_trials)

            cv_scores.append(study.best_value)
            self.best_params = study.best_params
        print(f" Лучшие параметры: {self.best_params}")
        print(f"📊 Лучшая Val Accuracy (Optuna): {np.mean(cv_scores):.4f}")

        # Ensemble 5x
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X[features])
        self.scalers.append(scaler)

        for seed in [42, 123, 777, 84, 126][:self.n_ensemble]:
            model = xgb.XGBClassifier(**self.best_params, random_state=seed)
            model.fit(X_scaled, y)
            self.models.append(model)

        self.feature_importance = np.mean([m.feature_importances_ for m in self.models], axis=0)
        self.oos_accuracy = float(np.mean(cv_scores))
        return {'cv_mean': np.mean(cv_scores), 'cv_std': np.std(cv_scores)}

    def predict(self, X: pd.DataFrame, features: List[str]) -> tuple:
        X_scaled = self.scalers[0].transform(X[features])
        probs = np.mean([m.predict_proba(X_scaled)[:, 1] for m in self.models], axis=0)
        predictions = (probs > 0.5).astype(int)
        return predictions, probs

    def print_results(self, X_test: pd.DataFrame, y_test: pd.Series,
                      live_row: pd.Series, live_probs: np.ndarray,
                      feature_names: List[str], symbol: str) -> None:
        """Полный вывод результатов с исправлениями"""

        # 1. OOS Test (используем ансамбль!)
        test_preds, test_probs = self.predict(X_test, feature_names)
        self.oos_accuracy = accuracy_score(y_test, test_preds)
        print(f"🚀 ФИНАЛЬНАЯ ENSEMBLE Accuracy на OOS TEST: {self.oos_accuracy:.4f}")
        print("=" * 60)
        print(classification_report(y_test, test_preds,
                                    target_names=['🔴 ПАДЕНИЕ', '🟢 РОСТ']))
        print()

        # 2. LIVE ПРОГНОЗ
        print(f"🎲 LIVE ПРОГНОЗ ДЛЯ СЛЕДУЮЩЕГО БАРА {symbol}:")
        print("=" * 60)
        print(f"📅 Дата последней свечи: {live_row['time']}")
        print(f"💰 Close: {live_row['close']:.5f}")

        signal_pred = 1 if live_probs.item() > 0.5 else 0
        confidence = np.max([1 - live_probs.item(), live_probs.item()])
        signal_text = '🟢 РОСТ (BUY)' if signal_pred == 1 else '🔴 ПАДЕНИЕ (SELL)'

        print(f"🎯 Сигнал: {signal_text} (Уверенность: {confidence:.1%})")
        print(f"📊 Вероятность: Рост={live_probs.item():.1%} | Падение={(1 - live_probs.item()):.1%}")

        # 3. Уровни S/R
        resistance = live_row.get('prev_max_high', np.nan)
        support = live_row.get('prev_min_low', np.nan)
        print(f"📈 Сопротивление (R): {resistance:.5f}")
        print(f"📉 Поддержка (S): {support:.5f}")

        # 4. Топ фич
        print("ТОП-15 фич ENSEMBLE:")  # <-- Убрать тире и пробелы вокруг заголовка
        print("-" * 40)
        feat_imp = self.get_feature_importance(feature_names)
        for i, (f, imp) in enumerate(feat_imp[:15], 1): #
            print(f"{i:2d}. {f:<25} {imp:>6.4f}")

    def get_feature_importance(self, feature_names: List[str]) -> List[tuple]:
        """"""
        if not hasattr(self, 'feature_importance') or self.feature_importance is None:
            return []

        imp_array = np.mean([m.feature_importances_ for m in self.models], axis=0)
        feat_imp = sorted(zip(feature_names, imp_array), key=lambda x: x[1], reverse=True)
        return feat_imp

    def save_models_only(self, path: str, features: list, oos_accuracy: float):
        """💾 Сохраняем ТОЛЬКО модели + метаданные"""
        data = {
            'ensemble_models': self.models,  # Только XGBoost!
            'feature_names': features,  # ✅ Имена фич!
            'oos_accuracy': oos_accuracy,
            'train_date': pd.Timestamp.now(),
            'n_features': len(features)
        }
        joblib.dump(data, path)
        print(f"💾 Сохранено: {path} ({os.path.getsize(path) / 1024 / 1024:.1f} MB)")

