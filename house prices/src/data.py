from pathlib import Path
import pandas as pd


def load_data(
    data_dir: str | Path,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Загружает обучающую и тестовую выборки House Prices."""
    data_dir = Path(data_dir)
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"

    if not train_path.exists():
        raise FileNotFoundError(f"Файл не найден: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Файл не найден: {test_path}")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    X = train.drop(columns=["SalePrice", "Id"])
    y = train["SalePrice"]
    X_test = test.drop(columns=["Id"])
    test_ids = test["Id"]

    return X, y, X_test, test_ids