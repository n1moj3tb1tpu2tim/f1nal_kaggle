# Titanic — Machine Learning from Disaster

Модульный ML/DL-пайплайн для задачи бинарной классификации выживаемости пассажиров Титаника (Kaggle).

## Структура проекта

```text
titanic/
├── config.py              # Пути, списки признаков, настройки CV и гиперпараметры DL
├── main.py                # Точка входа: обучение, валидация, сохранение метрик и сабмита
├── requirements.txt       # Зависимости проекта
├── data/                  # Исходные датасеты (train.csv, test.csv)
├── notebooks/
│   └── eda.ipynb          # Разведочный анализ данных (EDA), визуализации и выводы
├── outputs/
│   ├── metrics.csv        # Итоговая таблица метрик по всем моделям
│   └── submission.csv     # Предсказания лучшей модели для Kaggle
└── src/
    ├── data.py            # Загрузка данных и выделение таргета
    ├── preprocessing.py   # Feature Engineering и sklearn-препроцессинг без утечек
    ├── models.py          # Конфигурации классических моделей, бустингов и PyTorch MLP
    ├── train.py           # 5-fold Stratified CV, OOF-предсказания и ансамбли
    └── evaluate.py        # Расчёт Accuracy, ROC-AUC и F1


## Запуск проекта

```bash
pip install -r requirements.txt
python3 main.py
```