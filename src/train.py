"""Step 1: train and compare models on the AI4I 2020 dataset."""
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Machine failure"
CATEGORICAL = ["Type"]
NUMERIC = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def main():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("equipment-failure-prediction")

    df = pd.read_csv(ROOT / "data" / "ai4i2020.csv")
    # Only sensor columns are used. TWF, HDF, PWF, OSF and RNF describe
    # the failure itself, so including them would leak the answer.
    X, y = df[CATEGORICAL + NUMERIC], df[TARGET]

    # 60% train, 20% validation (to pick a model), 20% test (final score)
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)

    models = {
        "logistic": LogisticRegression(class_weight="balanced", max_iter=1000),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, class_weight="balanced",
            random_state=42),
    }

    fitted, scores = {}, {}
    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            prep = ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                ("num", StandardScaler(), NUMERIC),
            ])
            pipeline = Pipeline([("prep", prep), ("model", model)])
            pipeline.fit(X_train, y_train)

            validation_predictions = pipeline.predict_proba(X_val)[:, 1]
            pr_auc = average_precision_score(y_val, validation_predictions)

            mlflow.log_params(model.get_params())
            mlflow.log_metric("validation_pr_auc", pr_auc)
            mlflow.log_input(mlflow.data.from_pandas(df, name="ai4i2020"), context="training")
            mlflow.sklearn.log_model(pipeline, "model")

            fitted[name] = pipeline
            scores[name] = pr_auc
            print(f"{name}: validation PR-AUC = {pr_auc:.3f}")

    best = max(scores, key=scores.get)
    test_predictions = fitted[best].predict(X_test)
    test_report = classification_report(
        y_test, test_predictions, digits=3
    )
    print(f"\nBest model: {best}. Test set results:")
    print(test_report)

    with mlflow.start_run(run_name=f"{best}-test"):
        mlflow.log_param("selected_model", best)
        mlflow.log_metric("test_accuracy", accuracy_score(y_test, test_predictions))
        mlflow.log_metric(
            "test_failure_f1",
            f1_score(y_test, test_predictions, pos_label=1),
        )
        mlflow.sklearn.log_model(fitted[best], "model")

    joblib.dump(fitted[best], ROOT / "models" / "model.joblib")


if __name__ == "__main__":
    main()
