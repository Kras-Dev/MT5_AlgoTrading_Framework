import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
import hmmlearn.hmm as hmm


class HMMManager:
    """HMM с правильным live transform (из 2-го кода)."""

    def __init__(self, n_states: int = 3):
        self.n_states = n_states
        self.model = None
        self.scaler = None

    def fit_and_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        features_hmm = pd.DataFrame()
        features_hmm['return'] = df['close'].pct_change() * 100
        features_hmm['volatility'] = df['range'] / df['close'].shift(1) * 100
        features_hmm = features_hmm.dropna()

        self.scaler = RobustScaler()
        X_scaled = self.scaler.fit_transform(features_hmm)

        self.model = hmm.GaussianHMM(n_components=self.n_states,
                                     covariance_type="diag", n_iter=100, random_state=42)
        self.model.fit(X_scaled)

        hidden_states = self.model.predict(X_scaled)
        probs = self.model.predict_proba(X_scaled)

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
        probs = self.model.predict_proba(X_scaled).flatten()

        live_row_df['hmm_state'] = np.argmax(probs)
        for i in range(self.n_states):
            live_row_df[f'hmm_prob_state_{i}'] = probs[i]
        return live_row_df