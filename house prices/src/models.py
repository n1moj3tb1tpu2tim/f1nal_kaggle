import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.dl import PyTorchMLPRegressor
from src.preprocessing import build_preprocessor


def build_models(X: pd.DataFrame, models_cfg: dict) -> dict[str, Pipeline]:
    """Создаёт словарь пайплайнов для всех включённых в конфиге моделей."""
    models: dict[str, Pipeline] = {}

    if models_cfg.get("linear_regression", {}).get("enabled", False):
        models["LinearRegression"] = Pipeline([
            ("preprocessor", build_preprocessor(X, scale=True, sparse_output=True)),
            ("model", LinearRegression()),
        ])

    if models_cfg.get("ridge", {}).get("enabled", False):
        cfg = models_cfg["ridge"]
        models["Ridge"] = Pipeline([
            ("preprocessor", build_preprocessor(X, scale=True, sparse_output=True)),
            ("model", Ridge(alpha=cfg.get("alpha", 10.0))),
        ])

    if models_cfg.get("lasso", {}).get("enabled", False):
        cfg = models_cfg["lasso"]
        models["Lasso"] = Pipeline([
            ("preprocessor", build_preprocessor(X, scale=True, sparse_output=True)),
            ("model", Lasso(alpha=cfg.get("alpha", 0.0005), max_iter=10000)),
        ])

    if models_cfg.get("elasticnet", {}).get("enabled", False):
        cfg = models_cfg["elasticnet"]
        models["ElasticNet"] = Pipeline([
            ("preprocessor", build_preprocessor(X, scale=True, sparse_output=True)),
            ("model", ElasticNet(
                alpha=cfg.get("alpha", 0.0005),
                l1_ratio=cfg.get("l1_ratio", 0.5),
                max_iter=10000,
            )),
        ])

    if models_cfg.get("knn", {}).get("enabled", False):
        cfg = models_cfg["knn"]
        models["KNN"] = Pipeline([
            ("preprocessor", build_preprocessor(X, scale=True, sparse_output=True)),
            ("model", KNeighborsRegressor(
                n_neighbors=cfg.get("n_neighbors", 9),
                weights=cfg.get("weights", "distance"),
            )),
        ])

    if models_cfg.get("decision_tree", {}).get("enabled", False):
        cfg = models_cfg["decision_tree"]
        models["DecisionTree"] = Pipeline([
            ("preprocessor", build_preprocessor(X, scale=False, sparse_output=True)),
            ("model", DecisionTreeRegressor(
                max_depth=cfg.get("max_depth", 8),
                random_state=cfg.get("random_state", 42),
            )),
        ])

    if models_cfg.get("random_forest", {}).get("enabled", False):
        cfg = models_cfg["random_forest"]
        models["RandomForest"] = Pipeline([
            ("preprocessor", build_preprocessor(X, scale=False, sparse_output=True)),
            ("model", RandomForestRegressor(
                n_estimators=cfg.get("n_estimators", 200),
                max_depth=cfg.get("max_depth"),
                random_state=cfg.get("random_state", 42),
                n_jobs=-1,
            )),
        ])

    if models_cfg.get("hist_gb", {}).get("enabled", False):
        cfg = models_cfg["hist_gb"]
        models["HistGradientBoosting"] = Pipeline([
            ("preprocessor", build_preprocessor(X, scale=False, sparse_output=False)),
            ("model", HistGradientBoostingRegressor(
                max_iter=cfg.get("max_iter", 500),
                learning_rate=cfg.get("learning_rate", 0.05),
                max_leaf_nodes=cfg.get("max_leaf_nodes", 31),
                random_state=cfg.get("random_state", 42),
            )),
        ])

    if models_cfg.get("catboost", {}).get("enabled", False):
        cfg = models_cfg["catboost"]
        models["CatBoost"] = Pipeline([
            ("preprocessor", build_preprocessor(X, scale=False, sparse_output=True)),
            ("model", CatBoostRegressor(
                iterations=cfg.get("iterations", 800),
                depth=cfg.get("depth", 6),
                learning_rate=cfg.get("learning_rate", 0.05),
                loss_function="RMSE",
                random_seed=cfg.get("random_seed", 42),
                verbose=False,
            )),
        ])

    if models_cfg.get("mlp", {}).get("enabled", False):
        cfg = models_cfg["mlp"]
        models["PyTorch_MLP"] = Pipeline([
            ("preprocessor", build_preprocessor(X, scale=True, sparse_output=False)),
            ("model", PyTorchMLPRegressor(
                hidden_dims=tuple(cfg.get("hidden_dims", [128, 64])),
                dropout=cfg.get("dropout", 0.2),
                lr=cfg.get("lr", 0.001),
                weight_decay=cfg.get("weight_decay", 0.0001),
                batch_size=cfg.get("batch_size", 32),
                epochs=cfg.get("epochs", 150),
                patience=cfg.get("patience", 20),
                random_state=cfg.get("random_state", 42),
            )),
        ])

    return models