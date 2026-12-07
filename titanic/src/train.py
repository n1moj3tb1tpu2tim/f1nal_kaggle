from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import N_SPLITS, RANDOM_STATE
from src.evaluate import compute_metrics


def run_cv_experiments(
    models: Dict[str, object],
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Обучает модели по Stratified K-Fold, строит ансамбли и возвращает таблицу метрик."""
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    records = []
    oof_probas: Dict[str, np.ndarray] = {}
    test_probas: Dict[str, np.ndarray] = {}

    for name, model in models.items():
        print(f"Training {name}...", flush=True)
        oof_pred = np.zeros(len(X), dtype=float)
        test_fold_preds = np.zeros((N_SPLITS, len(X_test)), dtype=float)
        fold_accs = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
            X_va = X.iloc[val_idx]

            fold_model = clone(model)
            fold_model.fit(X_tr, y_tr)

            val_proba = fold_model.predict_proba(X_va)[:, 1]
            oof_pred[val_idx] = val_proba
            test_fold_preds[fold] = fold_model.predict_proba(X_test)[:, 1]

            fold_metrics = compute_metrics(y.iloc[val_idx].values, val_proba)
            fold_accs.append(fold_metrics["accuracy"])

        oof_probas[name] = oof_pred
        test_probas[name] = test_fold_preds.mean(axis=0)

        overall = compute_metrics(y.values, oof_pred)
        records.append(
            {
                "model": name,
                "cv_accuracy": round(overall["accuracy"], 5),
                "std_accuracy": round(float(np.std(fold_accs)), 5),
                "cv_roc_auc": round(overall["roc_auc"], 5),
                "cv_f1": round(overall["f1"], 5),
            }
        )

    # Формируем матрицу OOF-предсказаний базовых моделей для ансамблей
    base_names = list(models.keys())
    oof_matrix = np.column_stack([oof_probas[m] for m in base_names])
    test_matrix = np.column_stack([test_probas[m] for m in base_names])

    # 1. Ансамбль: простое усреднение (Soft Voting / Blending)
    blend_oof = oof_matrix.mean(axis=1)
    blend_test = test_matrix.mean(axis=1)
    test_probas["Ensemble_SoftVoting"] = blend_test
    blend_metrics = compute_metrics(y.values, blend_oof)
    records.append(
        {
            "model": "Ensemble_SoftVoting",
            "cv_accuracy": round(blend_metrics["accuracy"], 5),
            "std_accuracy": 0.0,
            "cv_roc_auc": round(blend_metrics["roc_auc"], 5),
            "cv_f1": round(blend_metrics["f1"], 5),
        }
    )

    # 2. Ансамбль: Стекинг через LogisticRegression (мета-модель обучается строго по CV)
    stack_logreg = LogisticRegression(C=0.5, random_state=RANDOM_STATE)
    stack_lr_oof = cross_val_predict(
        stack_logreg, oof_matrix, y.values, cv=skf, method="predict_proba"
    )[:, 1]
    stack_logreg.fit(oof_matrix, y.values)
    test_probas["Ensemble_Stacking_LogReg"] = stack_logreg.predict_proba(test_matrix)[
        :, 1
    ]
    stack_lr_metrics = compute_metrics(y.values, stack_lr_oof)
    records.append(
        {
            "model": "Ensemble_Stacking_LogReg",
            "cv_accuracy": round(stack_lr_metrics["accuracy"], 5),
            "std_accuracy": 0.0,
            "cv_roc_auc": round(stack_lr_metrics["roc_auc"], 5),
            "cv_f1": round(stack_lr_metrics["f1"], 5),
        }
    )

    # 3. Ансамбль: Стекинг через Ridge
    stack_ridge = Ridge(alpha=10.0, random_state=RANDOM_STATE)
    stack_ridge_oof = np.clip(
        cross_val_predict(stack_ridge, oof_matrix, y.values, cv=skf), 0.0, 1.0
    )
    stack_ridge.fit(oof_matrix, y.values)
    test_probas["Ensemble_Stacking_Ridge"] = np.clip(
        stack_ridge.predict(test_matrix), 0.0, 1.0
    )
    stack_ridge_metrics = compute_metrics(y.values, stack_ridge_oof)
    records.append(
        {
            "model": "Ensemble_Stacking_Ridge",
            "cv_accuracy": round(stack_ridge_metrics["accuracy"], 5),
            "std_accuracy": 0.0,
            "cv_roc_auc": round(stack_ridge_metrics["roc_auc"], 5),
            "cv_f1": round(stack_ridge_metrics["f1"], 5),
        }
    )

    results_df = (
        pd.DataFrame(records)
        .sort_values(by=["cv_accuracy", "cv_roc_auc"], ascending=False)
        .reset_index(drop=True)
    )
    return results_df, test_probas