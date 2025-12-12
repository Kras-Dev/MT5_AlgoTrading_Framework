# MT5_AlgoTrading_Framework

Проект реализует фреймворк для алгоритмического трейдинга с использованием MetaTrader 5 (MT5), XGBoost и библиотеки Optuna для оптимизации гиперпараметров. Код структурирован по модулям для чистоты и расширяемости.

## Структура проекта
MT5_AlgoTrading_Framework/
│
├── main.py # Главный файл запуска (Оркестратор)
├── config.py # Конфигурационные данные (логины, пароли)
├── data_manager.py # Загрузка и подготовка данных из MT5
├── feature_engineering.py # Классы и функции для создания признаков (Features)
├── model_trainer.py # Обучение модели, Optuna HPO, Ensemble
├── trading_framework.py # Заглушка для управления торгами и сделками (Manager/Broker)
└── utils/
├── mt5_sockets.py # Заглушка для сокетного общения с терминалом
└── telegram_bot.py # Заглушка для интеграции с Telegram