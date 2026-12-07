import numpy as np
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from src.evaluate import rmsle


def train_cv(
    model,
    X,
    y,
    X_test,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    """Обучает модель на KFold, возвращает метрики, OOF и тестовые предсказания."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    scores = []
    oof_preds = np.zeros(len(X), dtype=float)
    test_preds_folds = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        fold_model = clone(model)
        fold_model.fit(X_train, np.log1p(y_train))

        val_pred = np.maximum(np.expm1(fold_model.predict(X_val)), 0)
        oof_preds[val_idx] = val_pred

        score = rmsle(y_val, val_pred)
        scores.append(score)

        test_pred = np.maximum(np.expm1(fold_model.predict(X_test)), 0)
        test_preds_folds.append(test_pred)

        print(f"  Fold {fold}: RMSLE = {score:.5f}")

    return {
        "mean_rmsle": float(np.mean(scores)),
        "std_rmsle": float(np.std(scores)),
        "oof_preds": oof_preds,
        "test_preds": np.mean(test_preds_folds, axis=0),
    }


def evaluate_ensembles(
    oof_dict: dict[str, np.ndarray],
    test_dict: dict[str, np.ndarray],
    y,
    alpha: float = 1.0,
) -> list[dict]:
    """Строит простое усреднение и Stacking через Ridge по OOF-предсказаниям."""
    model_names = list(oof_dict.keys())
    oof_matrix = np.column_stack([np.log1p(oof_dict[m]) for m in model_names])
    test_matrix = np.column_stack([np.log1p(test_dict[m]) for m in model_names])

    # 1. Простое усреднение в лог-шкале
    blend_oof = np.expm1(np.mean(oof_matrix, axis=1))
    blend_test = np.maximum(np.expm1(np.mean(test_matrix, axis=1)), 0)
    blend_score = rmsle(y, blend_oof)

    # 2. Стекинг через Ridge
    meta_model = Ridge(alpha=alpha)
    meta_model.fit(oof_matrix, np.log1p(y))
    stack_oof = np.expm1(meta_model.predict(oof_matrix))
    stack_test = np.maximum(np.expm1(meta_model.predict(test_matrix)), 0)
    stack_score = rmsle(y, stack_oof)

    return [
        {
            "model": "Ensemble_Blend",
            "mean_rmsle": blend_score,
            "std_rmsle": "-",
            "test_preds": blend_test,
        },
        {
            "model": "Ensemble_Stacking_Ridge",
            "mean_rmsle": stack_score,
            "std_rmsle": "-",
            "test_preds": stack_test,
        },
    ]