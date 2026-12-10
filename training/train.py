"""Обучение модели регрессии Fare (Titanic, вариант B) с логированием в MLflow.

Данные, признаки и предобработка — как в lab-06 stage 3 (train_model.py).
--model linear -> LinearRegression (версия 1), --model ridge -> Ridge (версия 2).
Обе модели регистрируются под одним именем registered_model_name.
"""

import argparse
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path(__file__).resolve().parent / "data" / "titanic_train.csv"
REGISTERED_NAME = "titanic-fare-regressor"

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Embarked"]
TARGET = "Fare"


def build_model(kind: str) -> Pipeline:
    numeric_features = ["Pclass", "Age", "SibSp", "Parch"]
    categorical_features = ["Sex", "Embarked"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )
    regressor = LinearRegression() if kind == "linear" else Ridge(alpha=1.0)
    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["linear", "ridge"], default="linear")
    args = parser.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))

    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=[TARGET]).copy()
    X = df[FEATURES]
    y = df[TARGET]

    model = build_model(args.model)
    with mlflow.start_run(run_name=f"{args.model}-regression"):
        model.fit(X, y)
        pred = model.predict(X)

        mlflow.log_params(
            {
                "model_type": type(model.named_steps["regressor"]).__name__,
                "features": ",".join(FEATURES),
                "target": TARGET,
                "samples": len(df),
                **model.named_steps["regressor"].get_params(),
            }
        )
        metrics = {
            "r2_train": r2_score(y, pred),
            "rmse_train": mean_squared_error(y, pred) ** 0.5,
            "mae_train": mean_absolute_error(y, pred),
        }
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=REGISTERED_NAME,
            signature=infer_signature(X, pred),
        )
        print(f"model={args.model} samples={len(df)} " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()