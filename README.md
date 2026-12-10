# mlflow-model-registry-lab

Лабораторная работа 7 (АМО): Model Registry в MLflow. Продолжение lab-06 stage 3 (Titanic, регрессия Fare, вариант B).

- `training/` — `train.py` (`--model linear` → версия 1, `--model ridge` → версия 2), данные, зависимости.
- `app/` — сервис инференса `inference-api:v4.0` (модель берётся из `models:/titanic-fare-regressor@champion`).
- `k8s/` — манифесты: namespace, MLflow (PVC, Deployment, Service), inference-api (Deployment, Service).