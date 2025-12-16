# feature_engineering.py
# Модуль для создания технических индикаторов и признаков на основе Price Action
from typing import Tuple

import numpy as np
import pandas as pd


class FeatureEngineer:
    """Создание финансовых фич из OHLCV."""

    @staticmethod
    def calculate_prev_extremes(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df['is_local_max'] = ((df['high'] > df['high'].shift(1)) &
                             (df['high'] > df['high'].shift(2)) &
                             (df['high'] > df['high'].shift(-1)) &
                             (df['high'] > df['high'].shift(-2)))
        df['is_local_min'] = ((df['low'] < df['low'].shift(1)) &
                             (df['low'] < df['low'].shift(2)) &
                             (df['low'] < df['low'].shift(-1)) &
                             (df['low'] < df['low'].shift(-2)))

        # Расстояния до экстремумов O(n)
        df['prev_max_high'] = df['high'].where(df['is_local_max']).ffill()
        df['prev_min_low'] = df['low'].where(df['is_local_min']).ffill()
        return df

    @staticmethod
    def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
        """RSI индикатор."""
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    @staticmethod
    def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """ATR (Average True Range)."""
        high_low = df['high'] - df['low']
        high_close = (df['high'] - df['close'].shift()).abs()
        low_close = (df['low'] - df['close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()

    @staticmethod
    def bollinger_bands(close: pd.Series, period: int = 20) -> Tuple[pd.Series, pd.Series]:
        """Bollinger Bands верх/низ."""
        sma = close.rolling(period).mean()
        std = close.rolling(period).std()
        return sma + 2 * std, sma - 2 * std


    def generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Генерирует полный набор признаков для обучения модели."""
        df = df.copy()

        # Price Action
        df['body'] = df['close'] - df['open']
        df['range'] = df['high'] - df['low']
        df['body_pct'] = df['body'] / (df['open'] + 1e-6)
        df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
        df['typical_price'] = (df['high'] + df['low'] + df['close'])/3

        # Technical Indicators
        df['rsi'] = self.compute_rsi(df['close'], 14)
        df['atr'] = self.compute_atr(df, 14)
        df['bb_upper'], df['bb_lower'] = self.bollinger_bands(df['close'])
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-6)

        # Lags
        for lag in [1, 2, 3, 5, 10]:
            df[f'return_lag_{lag}'] = df['close'].pct_change(lag)
        # S/R + Extremes
        df = FeatureEngineer.calculate_prev_extremes(df)

        df['vol_cluster_10'] = df['close'].pct_change().rolling(10).std().rolling(5).mean()
        df['rsi_divergence'] = (df['rsi'] - df['rsi'].shift(5)) / (df['atr'] + 1e-6)
        df['volume_price_trend'] = (df['close'] - df['close'].shift(1)) * df['tick_volume']
        df['dist_to_sr'] = np.minimum(
            abs(df['close'] - df['prev_max_high'].fillna(df['high'])),
            abs(df['close'] - df['prev_min_low'].fillna(df['low']))
        ) / (df['atr'] + 1e-6)

        # --- Volume features ---

        vol = df['tick_volume']  # или 'volume' если есть реальный

        # 1. Относительный объём (контекст)
        for w in [10, 20, 50]:
            df[f'vol_mean_{w}'] = vol.rolling(w).mean()
            df[f'vol_rel_{w}'] = vol / (df[f'vol_mean_{w}'] + 1e-6)
            df[f'vol_zscore_{w}'] = (vol - df[f'vol_mean_{w}']) / (vol.rolling(w).std() + 1e-6)

        # 2. Связка объёма и размера/эффективности бара
        df['spread'] = df['high'] - df['low']
        df['efficiency'] = df['body'] / (df['spread'] + 1e-6)  # 0..1, направленность
        df['vol_per_spread'] = vol / (df['spread'] + 1e-6)
        df['vol_per_body'] = vol / (df['body'].abs() + 1e-6)

        # 4. Climax / выгорание тренда
        df['climax_bar'] = (
                (df['vol_zscore_50'] > 2.0) &  # аномальный объём
                (df['efficiency'] < 0.3)  # маленькое тело, много шума
        ).astype(int)

        # 🔥 Volume confirmation (ТОП-3!)
        df['min_vol_confirm'] = df['is_local_min'] * (df['vol_rel_20'] > 1.1)
        df['max_vol_confirm'] = df['is_local_max'] * (df['vol_rel_20'] > 1.1)

        # 🔥 ТОП-3 супер-фичи (ТОЛЬКО РАБОТАЮЩИЕ!)
        df['min_min_confirm'] = df['is_local_min'] * df['min_vol_confirm']  # ТОП-3!
        df['min_min_vol50'] = df['min_min_confirm'] * df['vol_rel_50']  # ТОП-3!
        df['max_max_vol50'] = df['is_local_max'] * df['vol_rel_50']  # Новая!

        # 🔥 ЯДЕРНАЯ РЕГРЕССИЯ Epanechnikov (ДО ffill!)
        def epanechnikov_kernel(u, h=10):
            K = 0.75 * (1 - (u / h) ** 2)
            return np.where(np.abs(u) <= h, K, 0)

        # 1. Быстрая ядерная регрессия vol_rel_20 (window=10)
        kernel_vol = df['vol_rel_20'].rolling(21, center=True).apply(
            lambda x: np.average(x, weights=epanechnikov_kernel(np.arange(-10, 11)))
        )
        df['kernel_vol_trend'] = kernel_vol.ffill().fillna(1.0)




        df = df.ffill().fillna(0)

        return df.dropna()