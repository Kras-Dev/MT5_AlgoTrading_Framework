import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from clastering.market_regime_clustering import MarketRegimeClustering
from feature_generation.feature_engineering import FeatureEngineer
from hmm_modeling.hmm_model import HMMManager


class LivePredictor:
    """Правильный live без переобучения:
    - predict_live_row работает с уже поднятым pipeline (trainer + HMM);
    - fast_live_predict работает от сохранённого .pkl и MT5.
    """

    def __init__(self, model_trainer=None, hmm_manager=None, features=None):
        self.model_trainer = model_trainer
        self.hmm_manager = hmm_manager
        self.features = features or []


    @staticmethod
    def load_model(symbol: str):
        """Загружает сохранённый ансамбль и метаданные."""
        model_path = f"optuna_models/trained_{symbol}_v1.pkl"
        # print(f"[LivePredictor] Пытаемся загрузить: {model_path}")

        if not Path(model_path).exists():
            print("[LivePredictor] ❌ Файл не найден")
            return None

        data = joblib.load(model_path)
        if not isinstance(data, dict):
            print("[LivePredictor] Ожидался dict, а не", type(data))
            return None

        try:
            oos = float(data.get("oos_accuracy", 0.0))
        except Exception as e:
            print("[LivePredictor] Не удалось привести oos_accuracy к float:", e)
            return None

        if oos <= 0:
            print("[LivePredictor] OOS <= 0, считаем модель невалидной")
            return None

        # print("[LivePredictor] ✅ Модель валидна, OOS =", oos)

        # пробуем подгрузить модель режимов
        regime_path = f"optuna_models/regime_{symbol}_v1.pkl"
        regime_model = None
        if Path(regime_path).exists():
            try:
                regime_model = MarketRegimeClustering.load(regime_path)
            except Exception as e:
                print(f"[LivePredictor] Не удалось загрузить regime-модель: {e}")

        return {
            "models": data["ensemble_models"],
            "features": data["feature_names"],
            "oos_accuracy": oos,
            "regime_model": regime_model,
        }
    @staticmethod
    def predict_from_files(symbol: str, df: pd.DataFrame, regime_model=None):
        """
        Live-прогноз из сохранённых моделей:
        возвращает prob роста, кластер, OOS, но НЕ принимает торговое решение.
        """

        model_data = LivePredictor.load_model(symbol)
        if not model_data:
            print("❌ Нет валидной модели")
            return None

        if regime_model is None:
            regime_model = model_data.get("regime_model")

        hmm_path = f"optuna_models/hmm_{symbol}_v1.pkl"
        if not Path(hmm_path).exists():
            print("❌ HMM файл не найден:", hmm_path)
            return None

        try:
            df_raw = df
            if df_raw is None or len(df_raw) < 20:
                print("❌ Нет данных MT5")
                return None

            engineer = FeatureEngineer()
            df_features = engineer.generate_features(df_raw)
            if df_features.empty:
                print("❌ Ошибка генерации фич")
                return None

            hmm_manager = HMMManager.load(hmm_path)
            df_hmm = hmm_manager.transform(df_features)

            required_features = model_data["features"]
            missing = [f for f in required_features if f not in df_hmm.columns]
            if missing:
                print("❌ В live нет фич:", missing)
                return None

            live_row = df_hmm[required_features].iloc[-1].values.reshape(1, -1)

            # ансамблевое предсказание
            probs = [m.predict_proba(live_row)[0] for m in model_data["models"]]
            avg_proba = np.mean(probs, axis=0)
            growth_prob = float(avg_proba[1])
            confidence = float(np.max(avg_proba))

            last_time = df_hmm["time"].iloc[-1]
            last_close = df_hmm["close"].iloc[-1]

            # кластер (если есть модель режимов)
            cluster = -1
            if regime_model is not None:
                df_for_cluster = df_hmm.replace([np.inf, -np.inf], np.nan).ffill().bfill()
                cluster = int(regime_model.predict_clusters(df_for_cluster.tail(1))[0])

            oos_acc = float(model_data["oos_accuracy"])

            return {
                "time": last_time,
                "close": last_close,
                "growth_prob": growth_prob,
                "confidence": confidence,
                "oos_accuracy": oos_acc,
                "cluster": cluster,
            }
        except Exception as e:
            print(f"💥 Ошибка предсказания: {e}")
            return None

    @staticmethod
    def generate_trade_decision(symbol: str, live: dict) -> dict:
        cfg_path = f"optuna_models/{symbol}_thresholds.json"

        if Path(cfg_path).exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f).get(symbol, {})
            buy_th = cfg.get("buy_threshold", 0.55)
            sell_th = cfg.get("sell_threshold", 0.45)
            # 🔥 Optuna параметры кластеров
            cluster_buy_adj = {int(k.split('_')[-1]): v for k, v in cfg.items() if k.startswith('buy_adj_')}
            cluster_sell_adj = {int(k.split('_')[-1]): v for k, v in cfg.items() if k.startswith('sell_adj_')}
        else:
            buy_th, sell_th = 0.55, 0.45
            cluster_buy_adj = cluster_sell_adj = {}

        growth_prob = live["growth_prob"]
        oos_acc = live["oos_accuracy"]
        cluster = live.get("cluster", -1)

        # 🔥 ЭФФЕКТИВНЫЕ ПОРОГИ ПО КЛАСТЕРУ (из Optuna)
        adjust = {
            "buy": cluster_buy_adj.get(cluster, 0),
            "sell": cluster_sell_adj.get(cluster, 0)
        }
        effective_buy_th = buy_th + adjust["buy"]
        effective_sell_th = sell_th + adjust["sell"]

        if oos_acc < 0.6:
            signal, position = "NEUTRAL", None
        elif growth_prob > effective_buy_th:
            signal, position = "🟢 BUY", 1
        elif growth_prob < effective_sell_th:
            signal, position = "🔴 SELL", 0
        else:
            signal, position = "NEUTRAL", None

        return {
            **live,
            "signal": signal,
            "position": position,
            "buy_threshold": buy_th,
            "sell_threshold": sell_th,
            "effective_buy_threshold": effective_buy_th,
            "effective_sell_threshold": effective_sell_th,
            "cluster_adjust": adjust,
            "cluster": cluster,
        }