# Sandbox image: the place where LLM-written code runs.
# Build once:  docker build -t autods-sandbox:latest sandbox
# Rebuild when you add libraries (Week 4-5: add shap and optuna below).
FROM python:3.11-slim

# libgomp1 is required by LightGBM and XGBoost on slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    pandas numpy scipy scikit-learn xgboost lightgbm matplotlib joblib

WORKDIR /work
