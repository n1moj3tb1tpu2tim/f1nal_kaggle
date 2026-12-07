import warnings
import pandas as pd

from config import ID_COL, METRICS_PATH, OUTPUT_DIR, SUBMISSION_PATH, TARGET_COL
from src.data import load_data
from src.models import get_models
from src.train import run_cv_experiments

warnings.filterwarnings("ignore", category=UserWarning)


def main() -> None:
    """Запускает полный пайплайн обучения, валидации и генерации сабмита."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_test, test_ids = load_data()
    models = get_models()

    results_df, test_probas = run_cv_experiments(models, X_train, y_train, X_test)
    results_df.to_csv(METRICS_PATH, index=False)

    print("\n=== Final Results (5-fold Stratified CV) ===")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["model"]
    best_preds = (test_probas[best_model_name] >= 0.5).astype(int)

    submission = pd.DataFrame({ID_COL: test_ids, TARGET_COL: best_preds})
    submission.to_csv(SUBMISSION_PATH, index=False)

    print(f"\nBest model: {best_model_name}")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"Submission saved to: {SUBMISSION_PATH}")


if __name__ == "__main__":
    main()