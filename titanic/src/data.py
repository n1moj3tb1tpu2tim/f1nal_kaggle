from typing import Tuple
import pandas as pd

from config import TRAIN_PATH, TEST_PATH, TARGET_COL, ID_COL


def load_data() -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Загружает train и test датасеты и разделяет признаки, таргет и ID."""
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    y_train = train_df[TARGET_COL].astype(int)
    X_train = train_df.drop(columns=[TARGET_COL, ID_COL])

    test_ids = test_df[ID_COL]
    X_test = test_df.drop(columns=[ID_COL])

    return X_train, y_train, X_test, test_ids