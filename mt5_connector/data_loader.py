import MetaTrader5 as mt5
import pandas as pd
from utils.config_manager import load_config

_config = None


def get_config():
    """Получает конфиг (лениво)"""
    global _config
    if _config is None:
        _config = load_config()
    return _config


class DataLoader:
    """Загрузка сырых данных из MT5."""

    def __init__(self):
        """Инициализация MT5"""
        config = get_config()
        if config is None:
            raise FileNotFoundError("❌ config.yaml не найден в корне проекта!")

        if not mt5.initialize():
            raise ConnectionError(f"❌ MT5 initialize failed: {mt5.last_error()}")

        # ✅ Правильный логин
        if not mt5.login(config['login'], config['password'], config['server']):
            mt5.shutdown()
            raise ConnectionError(f"❌ MT5 login failed: {mt5.last_error()}")

        print(f"✅ MT5 подключён")

    def __del__(self):
        mt5.shutdown()

    @staticmethod
    def load_mt5_data(symbol: str, timeframe: int, count: int, start_pos: int = 1) -> pd.DataFrame:
        """Загружает OHLCV данные из MetaTrader5."""
        config = get_config()
        if config is None:
            return None

        if not mt5.symbol_select(symbol, True):
            print(f"❌ Символ {symbol} не выбран")
            return None

        rates = mt5.copy_rates_from_pos(symbol, timeframe, start_pos, count)

        if rates is None or len(rates) == 0:
            print(f"❌ Нет данных для {symbol}")
            return None

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        return df.dropna(subset=['time', 'close']).sort_values('time').reset_index(drop=True)