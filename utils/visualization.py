import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from sklearn.metrics import accuracy_score

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


def plot_results(df: pd.DataFrame,
                 y_true: pd.Series,
                 y_pred: pd.Series,
                 symbol: str,
                 full_df: pd.DataFrame = None,
                 train_end_idx: int = None):
    """
    📈 График цены + Train/Test + OOS сигналы.
    Ось X: yy-mm,dd
    В статус‑баре (x, y): (mm-dd, price)
    """

    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(20, 10))

    # ----- Полный график Train/Test -----
    if full_df is not None and train_end_idx is not None:
        ax.plot(full_df['time'], full_df['close'],
                label='Цена', linewidth=1.5, alpha=0.7, color='gray')

        split_time = full_df['time'].iloc[train_end_idx]

        # Вертикальная линия разделения
        ax.axvline(x=split_time, color='gold', linestyle='--', linewidth=3,
                   label='Train → Test', alpha=0.9, zorder=10)

        # Фон Train/Test (необязательно, но наглядно)
        ax.axvspan(full_df['time'].min(), split_time,
                   color='blue', alpha=0.08)
        ax.axvspan(split_time, full_df['time'].max(),
                   color='gold', alpha=0.10)

    # ----- OOS подмножество -----
    df_test = df.iloc[y_true.index].copy()
    buy_signals = df_test[y_pred == 1]
    sell_signals = df_test[y_pred == 0]

    # Базовые точки, чтобы было видно, что прогноз на каждый бар
    ax.plot(df_test['time'], df_test['close'],
            color='white', linewidth=1.0, alpha=0.3, label='_hidden_all')
    plt.scatter(df_test['time'], df_test['close'],
                s=10, color='white', alpha=0.2, label='_all_points')

    # BUY / SELL
    ax.scatter(buy_signals['time'], buy_signals['close'],
               color='limegreen', marker='^', s=150,
               label='OOS BUY', zorder=15, linewidth=2,
               edgecolors='darkgreen')

    ax.scatter(sell_signals['time'], sell_signals['close'],
               color='crimson', marker='v', s=150,
               label='OOS SELL', zorder=15, linewidth=2,
               edgecolors='darkred')

    # ----- Формат оси X -----
    # yy-mm,dd на тиках
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%y-%m-%d'))
    # Автолокатор, чтобы не было >1000 тиков
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=15))

    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    # ----- Формат (x, y) в статус‑баре -----
    def format_coord(x, y):
        try:
            dt = mdates.num2date(x)
            return f'({dt:%m-%d}, {y:.5f})'
        except Exception:
            return f'(x={x:.2f}, y={y:.5f})'

    ax.format_coord = format_coord

    # ----- Оформление -----
    acc = accuracy_score(y_true, y_pred)
    ax.set_title(f'{symbol} | OOS Accuracy: {acc:.1%}',
                 fontsize=16, pad=20)
    ax.set_xlabel('Дата (YY-MM-DD)', fontsize=12)
    ax.set_ylabel('Цена', fontsize=12)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()
