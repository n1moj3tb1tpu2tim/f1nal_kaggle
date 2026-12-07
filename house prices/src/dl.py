import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, RegressorMixin
from torch.utils.data import DataLoader, TensorDataset


class HousePriceMLP(nn.Module):
    """Многослойный перцептрон с BatchNorm и Dropout для регрессии цен домов."""

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Прямой проход нейросети: возвращает тензор логитов/предсказаний размера (batch_size, 1)."""
        return self.network(x)


class PyTorchMLPRegressor(BaseEstimator, RegressorMixin):
    """Sklearn-совместимая обёртка для обучения HousePriceMLP с CosineAnnealingLR."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.2,
        lr: float = 0.001,
        weight_decay: float = 0.0001,
        batch_size: int = 32,
        epochs: int = 150,
        patience: int = 20,
        random_state: int = 42,
    ):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.random_state = random_state
        self.model_: HousePriceMLP | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Обучает нейросеть с внутренним валидационным разбиением для ранней остановки."""
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)

        # Выделяем 15% обучающего фолда для контроля early stopping
        n_samples = len(X_arr)
        indices = np.random.permutation(n_samples)
        val_size = max(1, int(0.15 * n_samples))
        val_idx, train_idx = indices[:val_size], indices[val_size:]

        X_tr = torch.tensor(X_arr[train_idx], dtype=torch.float32)
        y_tr = torch.tensor(y_arr[train_idx], dtype=torch.float32)
        X_va = torch.tensor(X_arr[val_idx], dtype=torch.float32)
        y_va = torch.tensor(y_arr[val_idx], dtype=torch.float32)

        train_loader = DataLoader(
            TensorDataset(X_tr, y_tr),
            batch_size=self.batch_size,
            shuffle=True,
        )

        self.model_ = HousePriceMLP(
            input_dim=X_arr.shape[1],
            hidden_dims=list(self.hidden_dims),
            dropout=self.dropout,
        )
        # Инициализируем выходной bias средним значением лог-таргета (~12.0),
        # чтобы нейросеть не стартовала с нуля и не упиралась в early stopping
        with torch.no_grad():
            self.model_.network[-1].bias.fill_(float(y_tr.mean().item()))  # type: ignore

        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.epochs,
        )

        best_val_loss = float("inf")
        best_state = None
        epochs_no_improve = 0

        for _ in range(self.epochs):
            self.model_.train()
            for X_batch, y_batch in train_loader:
                if len(X_batch) < 2:
                    continue
                optimizer.zero_grad()
                loss = criterion(self.model_(X_batch), y_batch)
                loss.backward()
                optimizer.step()

            scheduler.step()

            self.model_.eval()
            with torch.no_grad():
                val_loss = criterion(self.model_(X_va), y_va).item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(self.model_.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Возвращает предсказания обученной нейросети."""
        if self.model_ is None:
            raise RuntimeError("Модель ещё не обучена.")

        self.model_.eval()
        X_tensor = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)
        with torch.no_grad():
            return self.model_(X_tensor).cpu().numpy().ravel()