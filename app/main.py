import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from pydantic import BaseModel, Field

# Адрес MLflow берётся из переменной окружения MLFLOW_TRACKING_URI (см. k8s/inference/deployment.yaml)
MODEL_NAME = "titanic-fare-regressor"
MODEL_URI = f"models:/{MODEL_NAME}@champion"

model = mlflow.pyfunc.load_model(MODEL_URI)
registry_version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
print(f"loaded {MODEL_URI} -> registry version {registry_version}", flush=True)

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Embarked"]
MODEL_VERSION = "v4.0"
VARIANT = "titanic_fare"

app = FastAPI(title="Inference API — Titanic Fare", version=MODEL_VERSION)


class Passenger(BaseModel):
    Pclass: int = Field(..., ge=1, le=3, examples=[3])
    Sex: str = Field(..., examples=["male"])
    Age: float | None = Field(None, examples=[22.0])
    SibSp: int = Field(0, ge=0, examples=[1])
    Parch: int = Field(0, ge=0, examples=[0])
    Embarked: str | None = Field("S", examples=["S"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": MODEL_VERSION, "variant": VARIANT}


@app.post("/infer")
def infer(payload: Passenger) -> dict:
    row = pd.DataFrame([{f: getattr(payload, f) for f in FEATURES}])
    row["Age"] = row["Age"].astype("float64")  # None -> NaN, как требует сигнатура модели
    try:
        estimate = float(model.predict(row)[0])
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "model_version": MODEL_VERSION,
        "variant": VARIANT,
        "fare_estimate": round(estimate, 2),
    }