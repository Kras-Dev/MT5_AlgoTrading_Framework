import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
import hmmlearn.hmm as hmm


class HMMManager:
    """HMM с правильным live transform (из 2-го кода)."""

    def __init__(self, n_states: int = 3):
        self.n_states = n_states
        self.hmm_model = None
        self.scaler = None

    def fit_and_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        features_hmm = pd.DataFrame()
        features_hmm['return'] = df['close'].pct_change() * 100
        features_hmm['volatility'] = df['range'] / df['close'].shift(1) * 100
        features_hmm = features_hmm.dropna()

        self.scaler = RobustScaler()
        X_scaled = self.scaler.fit_transform(features_hmm)

        self.hmm_model = hmm.GaussianHMM(n_components=self.n_states,
                                     covariance_type="full", n_iter=150, random_state=42)
        self.hmm_model.fit(X_scaled)

        hidden_states = self.hmm_model.predict(X_scaled)
        probs = self.hmm_model.predict_proba(X_scaled)

        df.loc[features_hmm.index, 'hmm_state'] = hidden_states
        for i in range(self.n_states):
            df[f'hmm_prob_state_{i}'] = np.nan
            df.loc[features_hmm.index, f'hmm_prob_state_{i}'] = probs[:, i]
        return df

    def transform_live(self, live_row_df: pd.DataFrame, prev_close: float) -> pd.DataFrame:
        current_close = live_row_df['close'].iloc[0]
        current_range = live_row_df['range'].iloc[0]

        live_data = pd.DataFrame({
            'return': [(current_close / prev_close - 1) * 100],
            'volatility': [current_range / prev_close * 100]
        })
        X_scaled = self.scaler.transform(live_data)
        probs = self.hmm_model.predict_proba(X_scaled).flatten()

        live_row_df['hmm_state'] = np.argmax(probs)
        for i in range(self.n_states):
            live_row_df[f'hmm_prob_state_{i}'] = probs[i]
        return live_row_df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform для батча (live данные из MT5)."""
        if self.hmm_model is None or self.scaler is None:
            raise ValueError("[HMMManager] HMM или scaler не загружены. Вызовите load() или fit_and_transform()")
        features_hmm = pd.DataFrame()
        features_hmm['return'] = df['close'].pct_change() * 100
        features_hmm['volatility'] = df['range'] / df['close'].shift(1) * 100
        features_hmm = features_hmm.dropna()

        X_scaled = self.scaler.transform(features_hmm)
        hidden_states = self.hmm_model.predict(X_scaled)
        probs = self.hmm_model.predict_proba(X_scaled)

        df.loc[features_hmm.index, 'hmm_state'] = hidden_states
        for i in range(self.n_states):
            df[f'hmm_prob_state_{i}'] = np.nan
            df.loc[features_hmm.index, f'hmm_prob_state_{i}'] = probs[:, i]
        return df

    def save(self, path: str):
        joblib.dump({
            "model": self.hmm_model,
            "scaler": self.scaler,
            "n_states": self.n_states
        }, path)
        print(f"[HMMManager] 💾 HMM сохранён: {path}")

    @staticmethod
    def load(path: str) -> "HMMManager":
        data = joblib.load(path)
        mgr = HMMManager(data["n_states"])
        mgr.hmm_model = data["model"]
        mgr.scaler = data["scaler"]
        #print(f"[HMMManager] ✅ HMM загружен: {path}")
        return mgr