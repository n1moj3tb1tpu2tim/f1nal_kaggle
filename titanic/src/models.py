from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier  # type: ignore

from config import ACTIVE_MODELS, DL_PARAMS, RANDOM_STATE
from src.preprocessing import build_preprocessor


class _TabularMLP(nn.Module):
    """Многослойный перцептрон с BatchNorm и Dropout для бинарной классификации."""

    def __init__(self, input_dim: int, hidden_dims: list, dropout: float):
        super().__init__()
        layers = []
        in_features = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_features, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Прямой проход перцептрона, возвращает одномерный тензор логитов формы (batch_size,)."""
        return self.net(x).squeeze(-1)


class PyTorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Sklearn-совместимая обёртка над нейросетью PyTorch для табличных данных."""

    def __init__(
        self,
        hidden_dims=None,
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        epochs: int = 80,
        random_state: int = 42,
    ):
        self.hidden_dims = hidden_dims if hidden_dims is not None else [64, 32]
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Обучает нейросеть с использованием AdamW и CosineAnnealingLR."""
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.classes_ = np.array([0, 1])
        X_tensor = torch.tensor(np.asarray(X), dtype=torch.float32)
        y_tensor = torch.tensor(np.asarray(y), dtype=torch.float32)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=len(dataset) % self.batch_size == 1,
        )

        self.model_ = _TabularMLP(
            input_dim=X_tensor.shape[1],
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        )
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs
        )

        self.model_.train()
        for _ in range(self.epochs):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                logits = self.model_(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
            scheduler.step()

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Возвращает двумерный массив вероятностей классов (shape: [n_samples, 2])."""
        self.model_.eval()
        X_tensor = torch.tensor(np.asarray(X), dtype=torch.float32)
        with torch.no_grad():
            probs_pos = torch.sigmoid(self.model_(X_tensor)).numpy()
        return np.column_stack([1.0 - probs_pos, probs_pos])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Возвращает бинарные предсказания классов (0 или 1) по порогу 0.5."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def get_models() -> Dict[str, Pipeline]:
    """Возвращает словарь sklearn-пайплайнов со всеми разрешёнными моделями."""
    all_models = {
        "LogisticRegression": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        C=0.5, max_iter=1000, random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "KNN": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    KNeighborsClassifier(
                        n_neighbors=11, weights="distance", metric="manhattan"
                    ),
                ),
            ]
        ),
        "DecisionTree": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=4, min_samples_leaf=5, random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=6,
                        min_samples_leaf=3,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "CatBoost": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    CatBoostClassifier(
                        iterations=400,
                        depth=4,
                        learning_rate=0.03,
                        l2_leaf_reg=5.0,
                        random_seed=RANDOM_STATE,
                        verbose=0,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        max_depth=4,
                        learning_rate=0.03,
                        min_samples_leaf=10,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=3,
                        learning_rate=0.03,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="logloss",
                        n_jobs=1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "PyTorch_MLP": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    PyTorchMLPClassifier(
                        **DL_PARAMS, random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
    }

    return {name: model for name, model in all_models.items() if name in ACTIVE_MODELS}
