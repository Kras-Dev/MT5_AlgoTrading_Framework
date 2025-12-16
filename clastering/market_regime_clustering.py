import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

class MarketRegimeClustering:
    """
    Кластеризация баров (режимы рынка) по готовым фичам.

    Использование:
        rc = MarketRegimeClustering(
            n_clusters=4,
            exclude_cols=['target', 'time', 'open', 'high', 'low', 'close', 'tick_volume']
        )
        rc.fit(df_hmm)                       # обучить на истории
        df_with_clusters = rc.transform(df_hmm)  # добавить колонку 'cluster'
        stats = rc.compute_cluster_stats(df_with_clusters)  # P&L по кластерам
    """

    def __init__(self,
                 n_clusters: int = 4,
                 exclude_cols: list | None = None,
                 random_state: int = 42):
        self.n_clusters = n_clusters
        self.exclude_cols = exclude_cols or [
            'target', 'time', 'open', 'high', 'low', 'close', 'tick_volume'
        ]
        self.random_state = random_state

        self.scaler: StandardScaler | None = None
        self.kmeans: KMeans | None = None
        self.feature_names: list[str] | None = None
        self.best_long_cluster: int | None = None
        self.worst_long_cluster: int | None = None
        self.top_long_clusters: list[int] | None = None  # 👈 НОВОЕ
        self.bottom_long_clusters: list[int] | None = None

    def _prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """Выбирает набор фич и масштабирует их."""
        # сохраняем порядок фич
        if self.feature_names is None:
            self.feature_names = [c for c in df.columns if c not in self.exclude_cols]

        X = df[self.feature_names].values

        if self.scaler is None:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)

        return X_scaled

    def fit(self, df: pd.DataFrame) -> None:
        """Обучает кластеризатор на исторических данных."""
        X_scaled = self._prepare_features(df)

        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init='auto'
        )
        self.kmeans.fit(X_scaled)

    def predict_clusters(self, df: pd.DataFrame) -> np.ndarray:
        """Возвращает номера кластеров для переданного df."""
        if self.kmeans is None:
            raise RuntimeError("Сначала вызови fit(df) перед predict_clusters().")

        X_scaled = self._prepare_features(df)
        return self.kmeans.predict(X_scaled)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Возвращает копию df с добавленной колонкой 'cluster'."""
        df_out = df.copy()
        df_out['cluster'] = self.predict_clusters(df_out)
        return df_out

    def compute_cluster_stats(self, df: pd.DataFrame,
                              ret_col: str = 'ret_next') -> pd.DataFrame:
        """
        Считает простую статистику по кластерам: средняя доходность,
        волатильность, winrate лонга.
        Ожидает, что в df уже есть 'cluster' и колонка ret_col.
        """
        if 'cluster' not in df.columns:
            raise ValueError("В df нет колонки 'cluster'. Сначала вызови transform().")

        if ret_col not in df.columns:
            # если нет, считаем доходность следующего бара
            df = df.copy()
            df[ret_col] = df['close'].shift(-1) / df['close'] - 1

        def winrate_long(x: pd.Series) -> float:
            return float((x > 0).mean())

        stats = df.groupby('cluster').agg(
            n=(ret_col, 'count'),
            mean_ret=(ret_col, 'mean'),
            std_ret=(ret_col, 'std'),
            winrate_long=(ret_col, winrate_long),
        ).sort_index()

        # ФИКС NaN КЛАСТЕРОВ:
        stats = stats[stats['n'] >= 10]  # Минимум 10 наблюдений!
        stats = stats.dropna()  # Убрать NaN std_ret
        print(f"📊 Надёжных кластеров: {len(stats)} из {self.n_clusters}")
        return stats

    def save(self, path: str) -> None:
        """Сохраняет кластеризатор (скейлер, kmeans, фичи) в файл."""
        obj = {
            "n_clusters": self.n_clusters,
            "exclude_cols": self.exclude_cols,
            "random_state": self.random_state,
            "scaler": self.scaler,
            "kmeans": self.kmeans,
            "feature_names": self.feature_names,
            "best_long_cluster": self.best_long_cluster,
            "worst_long_cluster": self.worst_long_cluster,
            "top_long_clusters": self.top_long_clusters,
            "bottom_long_clusters": self.bottom_long_clusters
        }
        joblib.dump(obj, path)
        print(f"[MarketRegimeClustering] 💾 Clustering сохранён: {path}")

    @classmethod
    def load(cls, path: str) -> "MarketRegimeClustering":
        """Загружает кластеризатор из файла."""
        obj = joblib.load(path)
        rc = cls(
            n_clusters=obj["n_clusters"],
            exclude_cols=obj["exclude_cols"],
            random_state=obj["random_state"],
        )
        rc.scaler = obj["scaler"]
        rc.kmeans = obj["kmeans"]
        rc.feature_names = obj["feature_names"]
        rc.best_long_cluster = obj.get("best_long_cluster")
        rc.worst_long_cluster = obj.get("worst_long_cluster")
        rc.top_long_clusters = obj.get("top_long_clusters")
        rc.bottom_long_clusters = obj.get("bottom_long_clusters")
        return rc
