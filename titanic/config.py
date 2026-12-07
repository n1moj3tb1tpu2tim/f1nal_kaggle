from pathlib import Path

# Корневая директория проекта и пути к файлам
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
METRICS_PATH = OUTPUT_DIR / "metrics.csv"
SUBMISSION_PATH = OUTPUT_DIR / "submission.csv"

# Настройки задачи и кросс-валидации
TARGET_COL = "Survived"
ID_COL = "PassengerId"
RANDOM_STATE = 42
N_SPLITS = 5

# Списки признаков после Feature Engineering
NUMERIC_FEATURES = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "LogFare",
    "FamilySize",
    "FarePerPerson",
]

BINARY_FEATURES = [
    "IsAlone",
    "HasCabin",
]

CATEGORICAL_FEATURES = [
    "Sex",
    "Embarked",
    "Title",
    "Deck",
]

# Гиперпараметры нейросети (PyTorch MLP)
DL_PARAMS = {
    "hidden_dims": [64, 32],
    "dropout": 0.3,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 32,
    "epochs": 80,
}

# Список моделей для запуска (можно выборочно отключать)
ACTIVE_MODELS = [
    "LogisticRegression",
    "KNN",
    "DecisionTree",
    "RandomForest",
    "CatBoost",
    "HistGradientBoosting",
    "XGBoost",
    "PyTorch_MLP",
]