# House Prices — Advanced Regression Techniques

Модульный ML/DL-пайплайн для соревнования Kaggle [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

## Постановка задачи и метрика
* **Задача:** регрессия — предсказание итоговой стоимости жилых домов (`SalePrice`) по 79 признакам.
* **Метрика:** **RMSLE** (Root Mean Squared Logarithmic Error). Для прямой оптимизации метрики целевая переменная обучается в логарифмической шкале (`log1p(SalePrice)`), а при инференсе выполняется обратное преобразование (`expm1`).
* **Валидация:** 5-fold Cross-Validation (`KFold`, `shuffle=True`, `random_state=42`). Все этапы препроцессинга выполняются строго внутри фолдов через `sklearn.pipeline.Pipeline`, что исключает утечку данных (data leakage).

## Структура проекта
```text
house prices/
├── config.yaml              # Конфигурация гиперпараметров, CV и ансамблей
├── main.py                  # Точка входа: обучение, валидация, сохранение метрик и сабмита
├── requirements.txt         # Зафиксированные зависимости окружения
├── data/
│   └── raw/                 # Исходные train.csv и test.csv
├── notebooks/
│   └── eda.ipynb            # Исследовательский анализ данных (EDA) и прототипирование
├── results/
│   ├── metrics.csv          # Итоговая сводная таблица метрик (5-fold CV)
│   └── submission.csv       # Финальные предсказания лучшей модели для Kaggle
└── src/
    ├── data.py              # Загрузка данных
    ├── features.py          # Feature Engineering (TotalSF, TotalBath, HouseAge и др.)
    ├── preprocessing.py     # ColumnTransformer с раздельной обработкой пропусков
    ├── models.py            # Сборка пайплайнов (Ridge, RF, HistGB, CatBoost, MLP)
    ├── dl.py                # PyTorch MLP (BatchNorm, Dropout, AdamW, CosineAnnealingLR)
    ├── train.py             # Цикл кросс-валидации, блендинг и стекинг
    └── evaluate.py          # Реализация метрики RMSLE

## Запуск проекта
```bash
pip install -r requirements.txt
python3 main.py


## Результаты (5-fold CV)

| Модель | Mean RMSLE | Std RMSLE |
| :--- | :---: | :---: |
| **Ensemble_Stacking_Ridge** | **0.12208** | — |
| CatBoost | 0.12318 | 0.01783 |
| Ensemble_Blend | 0.13296 | — |
| HistGradientBoosting | 0.13396 | 0.01789 |
| Lasso | 0.14191 | 0.04232 |
| RandomForest | 0.14242 | 0.01888 |
| ElasticNet | 0.14392 | 0.03854 |
| Ridge | 0.14449 | 0.03956 |
| PyTorch_MLP | 0.15205 | 0.04289 |
| LinearRegression | 0.16877 | 0.04091 |
| KNN | 0.17002 | 0.01317 |
| DecisionTree | 0.21053 | 0.02442 |