import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score


def plot_results(df: pd.DataFrame, y_true: pd.Series, y_pred: pd.Series, symbol: str):
    """📈 График цены + BUY/SELL сигналы на OOS тесте"""

    plt.style.use('dark_background')
    plt.figure(figsize=(16, 8))

    # ✅ СИНХРОНИЗИРУЕМ df с y_test (166 строк!)
    df_test = df.iloc[y_true.index].copy()  # ТОЛЬКО OOS данные!

    # Цена
    plt.plot(df_test['time'], df_test['close'], label='Цена', linewidth=1.5, alpha=0.8, color='cyan')

    # ✅ МАСКА применяется к df_test (166=166)!
    buy_signals = df_test[y_pred == 1]
    sell_signals = df_test[y_pred == 0]  # ✅ df_test, НЕ df!

    plt.scatter(buy_signals['time'], buy_signals['close'],
                color='limegreen', marker='^', s=120, label='🟢 BUY', zorder=5, linewidth=2, edgecolors='darkgreen')
    plt.scatter(sell_signals['time'], sell_signals['close'],
                color='crimson', marker='v', s=120, label='🔴 SELL', zorder=5, linewidth=2, edgecolors='darkred')

    plt.title(f'🚀 {symbol} | OOS Тест ({len(y_pred)} сигналов) | Accuracy: {accuracy_score(y_true, y_pred):.1%}',
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Дата', fontsize=12)
    plt.ylabel('Цена', fontsize=12)
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()