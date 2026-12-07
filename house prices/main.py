from pathlib import Path
import pandas as pd
import yaml

from src.data import load_data
from src.features import add_features
from src.models import build_models
from src.train import evaluate_ensembles, train_cv


def load_config(config_path: str | Path = "config.yaml") -> dict:
    """Загружает конфигурацию эксперимента из YAML-файла."""
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main():
    """Запускает полный пайплайн обучения, сравнения моделей и генерации сабмита."""
    config = load_config()
    data_dir = Path(config["data"]["raw_dir"])
    results_dir = Path(config["data"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    X, y, X_test, test_ids = load_data(data_dir)

    if config.get("features", {}).get("use_feature_engineering", True):
        X = add_features(X)
        X_test = add_features(X_test)

    models = build_models(X, config["models"])
    n_splits = config["cv"]["n_splits"]
    random_state = config["cv"]["random_state"]

    metrics_rows = []
    oof_dict = {}
    test_dict = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        res = train_cv(
            model,
            X,
            y,
            X_test,
            n_splits=n_splits,
            random_state=random_state,
        )
        oof_dict[name] = res["oof_preds"]
        test_dict[name] = res["test_preds"]
        metrics_rows.append({
            "model": name,
            "mean_rmsle": res["mean_rmsle"],
            "std_rmsle": res["std_rmsle"],
        })

    if config.get("ensemble", {}).get("enabled", True) and len(oof_dict) >= 2:
        ensembles = evaluate_ensembles(
            oof_dict,
            test_dict,
            y,
            alpha=config["ensemble"].get("stacking_alpha", 1.0),
        )
        for ens in ensembles:
            test_dict[ens["model"]] = ens["test_preds"]
            metrics_rows.append({
                "model": ens["model"],
                "mean_rmsle": ens["mean_rmsle"],
                "std_rmsle": ens["std_rmsle"],
            })

    metrics_df = pd.DataFrame(metrics_rows).sort_values("mean_rmsle").reset_index(drop=True)
    metrics_df.to_csv(results_dir / "metrics.csv", index=False)

    best_model_name = metrics_df.loc[0, "model"]
    submission = pd.DataFrame({
        "Id": test_ids,
        "SalePrice": test_dict[best_model_name],
    })
    submission.to_csv(results_dir / "submission.csv", index=False)

    print("\n=== Final Results (5-fold CV) ===")
    print(metrics_df.to_string(index=False))
    print(f"\nBest model: {best_model_name}")
    print(f"Submission saved to: {results_dir / 'submission.csv'}")


if __name__ == "__main__":
    main()