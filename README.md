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

2. **Initialize Airflow**
   Ensure your `AIRFLOW_HOME` is set appropriately, or just run from your working directory:
   ```bash
   export AIRFLOW_HOME=$(pwd)/airflow
   airflow db init
   airflow users create \
       --username admin \
       --firstname Admin \
       --lastname User \
       --role Admin \
       --email admin@example.com \
       --password admin
   ```
   *Note: In Airflow 2.7+, you can also use `airflow standalone` for a quick local setup.*

3. **Deploy the DAG**
   Copy `mlops_airflow_mlflow_pipeline.py` and `Titanic-Dataset.csv` to your Airflow `dags/` folder.
   ```bash
   mkdir -p $AIRFLOW_HOME/dags
   cp mlops_airflow_mlflow_pipeline.py $AIRFLOW_HOME/dags/
   cp Titanic-Dataset.csv $AIRFLOW_HOME/dags/
   ```

4. **Start MLflow Tracking Server**
   In a new terminal window, start the MLflow server:
   ```bash
   mlflow server --host 127.0.0.1 --port 5000
   ```

5. **Start Airflow Services**
   If you aren't using `airflow standalone`, start the scheduler and webserver:
   ```bash
   airflow scheduler &
   airflow webserver --port 8080 &
   ```

## Running the Experiments (Task 10)

Navigate to Airflow UI (`http://localhost:8080`), enable the `mlops_airflow_mlflow_pipeline` DAG, and trigger it **3 times** manually using "Trigger DAG w/ config". 

Provide the following JSON configurations for each run to compare models in MLflow:

**Run 1:**
```json
{"n_estimators": 50, "max_depth": 3, "model_type": "random_forest"}
```

**Run 2:**
```json
{"n_estimators": 100, "max_depth": 5, "model_type": "random_forest"}
```

**Run 3:**
```json
{"max_iter": 200, "C": 1.0, "model_type": "logistic_regression"}
```

## Expected Results & Verification
- **Airflow UI**: You will see the parallel execution of `handle_missing` and `feature_eng`. The `validate_data` task will fail intentionally on the first attempt and succeed on the second (retry logic).
- **MLflow UI** (`http://localhost:5000`): Go to the `Titanic_Survival_Prediction` experiment to compare hyperparameters and metrics.
- **Model Registry**: Models with Accuracy ≥ 0.80 will be automatically registered in the MLflow Model Registry. Models below 0.80 will be marked as REJECTED in the run tags.
