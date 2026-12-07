import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


class TitanicFeatureEngineer(BaseEstimator, TransformerMixin):
    """Создаёт доменные признаки и заполняет групповые пропуски без утечки данных."""

    COMMON_TITLES = {"Mr", "Miss", "Mrs", "Master"}

    def __init__(self):
        self.age_medians_ = None
        self.global_age_median_ = None
        self.fare_medians_ = None
        self.global_fare_median_ = None

    @staticmethod
    def _extract_raw_features(df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()

        # Извлечение титула из имени и объединение редких титулов
        title = data["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False).fillna("Rare")
        title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
        data["Title"] = title.where(title.isin(TitanicFeatureEngineer.COMMON_TITLES), "Rare")

        # Признаки семьи
        data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
        data["IsAlone"] = (data["FamilySize"] == 1).astype(int)

        # Информация о каюте и палубе
        data["HasCabin"] = data["Cabin"].notna().astype(int)
        data["Deck"] = data["Cabin"].fillna("Missing").str[0]

        return data

    def fit(self, X: pd.DataFrame, y=None):
        data = self._extract_raw_features(X)

        self.age_medians_ = data.groupby(["Title", "Pclass"])["Age"].median()
        self.global_age_median_ = data["Age"].median()

        self.fare_medians_ = data.groupby("Pclass")["Fare"].median()
        self.global_fare_median_ = data["Fare"].median()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = self._extract_raw_features(X)

        # Заполнение Age групповой медианой по (Title, Pclass)
        group_ages = data.set_index(["Title", "Pclass"]).index.map(self.age_medians_)
        data["Age"] = data["Age"].fillna(pd.Series(group_ages, index=data.index))
        data["Age"] = data["Age"].fillna(self.global_age_median_)

        # Заполнение Fare групповой медианой по Pclass
        group_fares = data["Pclass"].map(self.fare_medians_)
        data["Fare"] = data["Fare"].fillna(group_fares).fillna(self.global_fare_median_)

        # Агрегированные финансовые признаки
        data["LogFare"] = np.log1p(data["Fare"].clip(lower=0))
        data["FarePerPerson"] = data["Fare"] / data["FamilySize"]

        selected_cols = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
        return data[selected_cols]


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Собирает полный sklearn-пайплайн препроцессинга для табличных признаков."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("bin", SimpleImputer(strategy="most_frequent"), BINARY_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ("feature_engineer", TitanicFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )