# MLOps Assignment 2 – Airflow & MLflow Pipeline

This repository contains an end-to-end Machine Learning pipeline orchestrating Titanic survival prediction using Apache Airflow and MLflow.

## Project Structure
- `mlops_airflow_mlflow_pipeline.py`: The main Airflow DAG.
- `requirements.txt`: Python package dependencies.
- `Titanic-Dataset.csv`: The dataset used for training.

## Setup Instructions

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```







## Results & Verification
- **Airflow UI**: You will see the parallel execution of `handle_missing` and `feature_eng`. The `validate_data` task will fail intentionally on the first attempt and succeed on the second (retry logic).
- **MLflow UI** (`http://localhost:5000`): Go to the `Titanic_Survival_Prediction` experiment to compare hyperparameters and metrics.
- **Model Registry**: Models with Accuracy ≥ 0.80 will be automatically registered in the MLflow Model Registry. Models below 0.80 will be marked as REJECTED in the run tags.
