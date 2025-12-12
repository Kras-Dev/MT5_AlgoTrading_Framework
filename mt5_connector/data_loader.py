import MetaTrader5 as mt5
import pandas as pd
from utils.config_manager import load_config

config = load_config()
if config:
    # Доступ к данным через вложенные словари
    mt5_login = config['login']
    mt5_server = config['server']
    mt5_password = config['password']

class DataLoader:
    """Загрузка сырых данных из MT5."""
    @staticmethod
    def load_mt5_data(symbol: str, timeframe: int, count: int) -> pd.DataFrame:
        """Загружает OHLCV данные из MetaTrader5."""

        if not mt5.initialize(login=mt5_login, server=mt5_server, password=mt5_password):
            print("MT5 initialize() failed, error code =", mt5.last_error())
            quit()

        rates = mt5.copy_rates_from_pos(symbol, timeframe, 1, count)
        mt5.shutdown()

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')

        return df.dropna(subset=['time', 'close']).sort_values('time').reset_index(drop=True)
