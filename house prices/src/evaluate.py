import numpy as np


def rmsle(y_true, y_pred) -> float:
    """Вычисляет RMSLE для предсказанных цен домов."""
    y_pred = np.maximum(y_pred, 0)

    return float(np.sqrt(
        np.mean(
            (np.log1p(y_true) - np.log1p(y_pred)) ** 2
        )
    ))