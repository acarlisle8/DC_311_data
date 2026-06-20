#!/usr/bin/env bash
# Launch the MLflow tracking UI against the repo-local run store.
# MLFLOW_ALLOW_FILE_STORE opts into the ./mlruns file backend on MLflow 3.x.
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri ./mlruns
