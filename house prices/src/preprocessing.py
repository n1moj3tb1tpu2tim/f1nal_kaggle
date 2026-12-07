import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ABSENCE_COLS = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure",
    "BsmtFinType1", "BsmtFinType2", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "PoolQC", "Fence", "MiscFeature",
]


def build_preprocessor(
    X: pd.DataFrame,
    scale: bool = True,
    sparse_output: bool = True,
) -> ColumnTransformer:
    """Создаёт ColumnTransformer с раздельной обработкой осмысленных пропусков."""
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()

    absence_cols = [col for col in ABSENCE_COLS if col in cat_cols]
    other_cat_cols = [col for col in cat_cols if col not in absence_cols]

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))

    num_pipeline = Pipeline(num_steps)

    absence_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=sparse_output)),
    ])

    other_cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=sparse_output)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("absence", absence_pipeline, absence_cols),
            ("other_cat", other_cat_pipeline, other_cat_cols),
        ],
        sparse_threshold=0.3 if sparse_output else 0.0,
    )