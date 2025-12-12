import pandas as pd
import numpy as np
from feature_generation.feature_engineering import FeatureEngineer


class TargetCreator:
    @staticmethod
    def create_target(df: pd.DataFrame, atr_mult: float = 0.5) -> pd.DataFrame:
        engineer = FeatureEngineer()
        atr = engineer.compute_atr(df)
        threshold = atr * atr_mult
        future_change = df['close'].shift(-1) - df['close']
        df['target'] = np.where(future_change > threshold, 1,
                                np.where(future_change < -threshold, 0, -1))
        return df[df['target'] != -1].reset_index(drop=True)