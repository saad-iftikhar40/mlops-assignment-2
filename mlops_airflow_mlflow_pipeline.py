"""
MLOps Assignment 2 – End-to-End ML Pipeline
============================================
Apache Airflow orchestrates the DAG; MLflow manages experiment tracking
and model registry.  Dataset: Titanic survival prediction.

DAG Dependency Graph (no cycles):
    ingest_data
        └─► validate_data  (retries=2; 1st attempt intentionally raises to demo retry)
                ├─► handle_missing  ─┐  (parallel)
                └─► feature_eng     ─┘
                        └─► encode_data
                                └─► train_model
                                        └─► evaluate_model
                                                └─► branch_on_accuracy
                                                        ├─► register_model  (accuracy ≥ 0.80)
                                                        └─► reject_model    (accuracy < 0.80)

Hyperparameters are passed via dag_run.conf for multi-run comparison (Task 10):
    {"n_estimators": 100, "max_depth": 5, "model_type": "random_forest"}
"""

import os
import json
import pickle
import tempfile
import logging
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.exceptions import AirflowException
from airflow.utils.trigger_rule import TriggerRule

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "Titanic-Dataset.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Titanic_Survival_Prediction"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Attempt counter file – used ONLY to demonstrate retry behaviour on first run.
_ATTEMPT_FILE = os.path.join(BASE_DIR, ".validate_attempt")

# ─────────────────────────────────────────────────────────────────────────────
# Default DAG arguments
# ─────────────────────────────────────────────────────────────────────────────
default_args = {
    "owner": "mlops_student",
    "depends_on_past": False,
    "start_date": datetime(2025, 1, 1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(seconds=30),
}

# ─────────────────────────────────────────────────────────────────────────────
# Helper: read hyperparameters from dag_run.conf with sensible defaults
# ─────────────────────────────────────────────────────────────────────────────
def _get_hyperparams(context: dict) -> dict:
    conf = context["dag_run"].conf or {}
    return {
        "model_type":   conf.get("model_type",   "random_forest"),
        "n_estimators": int(conf.get("n_estimators", 100)),
        "max_depth":    int(conf.get("max_depth",    5)),
        "max_iter":     int(conf.get("max_iter",     200)),
        "C":            float(conf.get("C",           1.0)),
    }


# ═════════════════════════════════════════════════════════════════════════════
# TASK 2 – Data Ingestion
# ═════════════════════════════════════════════════════════════════════════════
def ingest_data(**context):
    """
    Load Titanic CSV, print shape, log missing-value counts, push dataset path via XCom.
    """
    logging.info("─── Task 2: Data Ingestion ───")

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. "
            "Place Titanic-Dataset.csv next to the DAG file."
        )

    df = pd.read_csv(DATASET_PATH)

    # Print dataset shape
    print(f"[Ingestion] Dataset shape: {df.shape}")
    logging.info("Dataset shape: rows=%d  cols=%d", *df.shape)

    # Log missing values per column
    missing = df.isnull().sum()
    logging.info("Missing value counts:\n%s", missing[missing > 0].to_string())
    print("[Ingestion] Missing values:\n", missing[missing > 0])

    # Push path via XCom so downstream tasks can locate the file
    context["ti"].xcom_push(key="dataset_path", value=DATASET_PATH)
    logging.info("XCom pushed: dataset_path → %s", DATASET_PATH)
    return DATASET_PATH


# ═════════════════════════════════════════════════════════════════════════════
# TASK 3 – Data Validation  (retries=2, intentional 1st-attempt failure)
# ═════════════════════════════════════════════════════════════════════════════
def validate_data(**context):
    """
    Validate that Age and Embarked are not excessively missing (>30 %).
    The FIRST execution intentionally fails to demonstrate Airflow retry behaviour.
    On subsequent attempts the real validation is performed.
    """
    logging.info("─── Task 3: Data Validation ───")

    # ── Retry demonstration ──────────────────────────────────────────────────
    attempt = 0
    if os.path.exists(_ATTEMPT_FILE):
        with open(_ATTEMPT_FILE) as fh:
            attempt = int(fh.read().strip() or 0)

    attempt += 1
    with open(_ATTEMPT_FILE, "w") as fh:
        fh.write(str(attempt))

    if attempt == 1:
        logging.warning("[Retry Demo] First attempt — intentionally raising an error!")
        raise AirflowException(
            "Intentional failure on attempt 1 to demonstrate Airflow retry behaviour."
        )
    # ────────────────────────────────────────────────────────────────────────

    dataset_path = context["ti"].xcom_pull(
        task_ids="ingest_data", key="dataset_path"
    )
    df = pd.read_csv(dataset_path)
    total_rows = len(df)

    columns_to_check = ["Age", "Embarked"]
    for col in columns_to_check:
        missing_pct = df[col].isnull().sum() / total_rows * 100
        logging.info("Column '%s' — missing: %.2f%%", col, missing_pct)
        if missing_pct > 30:
            raise AirflowException(
                f"Validation FAILED: Column '{col}' has {missing_pct:.2f}% missing "
                f"values (threshold: 30%)."
            )

    logging.info("Validation PASSED — all columns within acceptable missing thresholds.")

    # Remove attempt counter so future DAG runs also demonstrate the retry
    os.remove(_ATTEMPT_FILE)


# ═════════════════════════════════════════════════════════════════════════════
# TASK 4a – Handle Missing Values  (parallel branch A)
# ═════════════════════════════════════════════════════════════════════════════
def handle_missing(**context):
    """
    Fill missing Age with median; fill missing Embarked with mode.
    Saves intermediate CSV to PROCESSED_DIR.
    """
    logging.info("─── Task 4a: Handle Missing Values ───")

    dataset_path = context["ti"].xcom_pull(
        task_ids="ingest_data", key="dataset_path"
    )
    df = pd.read_csv(dataset_path)

    age_median = df["Age"].median()
    df["Age"].fillna(age_median, inplace=True)
    logging.info("Filled Age NaN with median=%.2f", age_median)

    embarked_mode = df["Embarked"].mode()[0]
    df["Embarked"].fillna(embarked_mode, inplace=True)
    logging.info("Filled Embarked NaN with mode='%s'", embarked_mode)

    out_path = os.path.join(PROCESSED_DIR, "titanic_missing_handled.csv")
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="missing_handled_path", value=out_path)
    logging.info("Saved to %s", out_path)


# ═════════════════════════════════════════════════════════════════════════════
# TASK 4b – Feature Engineering  (parallel branch B)
# ═════════════════════════════════════════════════════════════════════════════
def feature_eng(**context):
    """
    Create FamilySize = SibSp + Parch + 1,  IsAlone = (FamilySize == 1).
    Saves intermediate CSV to PROCESSED_DIR.
    """
    logging.info("─── Task 4b: Feature Engineering ───")

    dataset_path = context["ti"].xcom_pull(
        task_ids="ingest_data", key="dataset_path"
    )
    df = pd.read_csv(dataset_path)

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    logging.info(
        "Created FamilySize (range %d–%d) and IsAlone",
        df["FamilySize"].min(), df["FamilySize"].max(),
    )

    out_path = os.path.join(PROCESSED_DIR, "titanic_features.csv")
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="features_path", value=out_path)
    logging.info("Saved to %s", out_path)


# ═════════════════════════════════════════════════════════════════════════════
# TASK 5 – Data Encoding
# ═════════════════════════════════════════════════════════════════════════════
def encode_data(**context):
    """
    Merge outputs of both parallel tasks, then:
      • Label-encode Sex (male→1, female→0)
      • One-hot encode Embarked (S/C/Q)
      • Drop irrelevant columns: Name, Ticket, Cabin, PassengerId
    """
    logging.info("─── Task 5: Data Encoding ───")

    # Pull both parallel outputs
    missing_path = context["ti"].xcom_pull(
        task_ids="handle_missing", key="missing_handled_path"
    )
    features_path = context["ti"].xcom_pull(
        task_ids="feature_eng", key="features_path"
    )

    df_missing  = pd.read_csv(missing_path)
    df_features = pd.read_csv(features_path)

    # Merge: take imputed Age/Embarked from df_missing, new cols from df_features
    df = df_missing.copy()
    df["FamilySize"] = df_features["FamilySize"]
    df["IsAlone"] = df_features["IsAlone"]

    # Label-encode Sex
    le = LabelEncoder()
    df["Sex"] = le.fit_transform(df["Sex"])          # female=0, male=1
    logging.info("Label-encoded Sex: %s", dict(zip(le.classes_, le.transform(le.classes_))))

    # One-hot encode Embarked
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=False)
    logging.info("One-hot encoded Embarked → columns added: %s",
                 [c for c in df.columns if c.startswith("Embarked")])

    # Drop irrelevant columns (if present)
    drop_cols = ["Name", "Ticket", "Cabin", "PassengerId"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
    logging.info("Dropped columns: %s", drop_cols)

    out_path = os.path.join(PROCESSED_DIR, "titanic_encoded.csv")
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="encoded_path", value=out_path)
    logging.info("Encoded dataset shape: %s  →  saved to %s", df.shape, out_path)


# ═════════════════════════════════════════════════════════════════════════════
# TASK 6 – Model Training with MLflow
# ═════════════════════════════════════════════════════════════════════════════
def train_model(**context):
    """
    Train Logistic Regression or Random Forest.
    Log hyperparameters, dataset size, and model artifact to MLflow.
    """
    logging.info("─── Task 6: Model Training ───")

    hp = _get_hyperparams(context)
    encoded_path = context["ti"].xcom_pull(
        task_ids="encode_data", key="encoded_path"
    )

    df = pd.read_csv(encoded_path)
    feature_cols = [c for c in df.columns if c != "Survived"]
    X = df[feature_cols]
    y = df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"{hp['model_type']}_run") as run:
        run_id = run.info.run_id
        logging.info("MLflow run_id: %s", run_id)

        # Log hyperparameters
        mlflow.log_params(hp)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

        # Log dataset size
        mlflow.log_metric("train_size", len(X_train))
        mlflow.log_metric("test_size",  len(X_test))

        # Build and train model
        if hp["model_type"] == "random_forest":
            model = RandomForestClassifier(
                n_estimators=hp["n_estimators"],
                max_depth=hp["max_depth"] if hp["max_depth"] > 0 else None,
                random_state=42,
            )
        else:
            model = LogisticRegression(
                max_iter=hp["max_iter"],
                C=hp["C"],
                random_state=42,
            )

        model.fit(X_train, y_train)
        logging.info("Model trained: %s", type(model).__name__)

        # Log model artifact
        mlflow.sklearn.log_model(model, artifact_path="model")

        # Persist test split for evaluation task
        split_data = {
            "X_test": X_test.values.tolist(),
            "y_test": y_test.values.tolist(),
            "feature_cols": feature_cols,
        }
        split_path = os.path.join(PROCESSED_DIR, "test_split.json")
        with open(split_path, "w") as fh:
            json.dump(split_data, fh)

        # Save model locally for evaluation task
        model_path = os.path.join(PROCESSED_DIR, "trained_model.pkl")
        with open(model_path, "wb") as fh:
            pickle.dump(model, fh)

        # Push run_id and paths via XCom
        context["ti"].xcom_push(key="mlflow_run_id", value=run_id)
        context["ti"].xcom_push(key="model_path",    value=model_path)
        context["ti"].xcom_push(key="split_path",    value=split_path)

    logging.info("Training complete. MLflow run_id: %s", run_id)


# ═════════════════════════════════════════════════════════════════════════════
# TASK 7 – Model Evaluation
# ═════════════════════════════════════════════════════════════════════════════
def evaluate_model(**context):
    """
    Compute Accuracy, Precision, Recall, F1.
    Log all metrics to the active MLflow run.
    Push accuracy via XCom for the branching operator.
    """
    logging.info("─── Task 7: Model Evaluation ───")

    run_id     = context["ti"].xcom_pull(task_ids="train_model", key="mlflow_run_id")
    model_path = context["ti"].xcom_pull(task_ids="train_model", key="model_path")
    split_path = context["ti"].xcom_pull(task_ids="train_model", key="split_path")

    with open(model_path, "rb") as fh:
        model = pickle.load(fh)
    with open(split_path) as fh:
        split_data = json.load(fh)

    X_test = np.array(split_data["X_test"])
    y_test = np.array(split_data["y_test"])

    y_pred = model.predict(X_test)

    accuracy  = accuracy_score(y_test,  y_pred)
    precision = precision_score(y_test, y_pred, average="binary", zero_division=0)
    recall    = recall_score(y_test,    y_pred, average="binary", zero_division=0)
    f1        = f1_score(y_test,        y_pred, average="binary", zero_division=0)

    logging.info("Accuracy : %.4f", accuracy)
    logging.info("Precision: %.4f", precision)
    logging.info("Recall   : %.4f", recall)
    logging.info("F1-Score : %.4f", f1)

    # Log metrics to the same MLflow run created in train_model
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({
            "accuracy":  accuracy,
            "precision": precision,
            "recall":    recall,
            "f1_score":  f1,
        })

    # Push accuracy for BranchPythonOperator
    context["ti"].xcom_push(key="accuracy", value=accuracy)
    logging.info("XCom pushed: accuracy=%.4f", accuracy)


# ═════════════════════════════════════════════════════════════════════════════
# TASK 8 – Branching Logic
# ═════════════════════════════════════════════════════════════════════════════
def branch_on_accuracy(**context):
    """
    BranchPythonOperator callback.
    Returns 'register_model' if accuracy ≥ 0.80, else 'reject_model'.
    """
    accuracy = context["ti"].xcom_pull(
        task_ids="evaluate_model", key="accuracy"
    )
    logging.info("Branching — accuracy=%.4f  threshold=0.80", accuracy)

    if accuracy >= 0.80:
        logging.info("→ Routing to: register_model")
        return "register_model"
    else:
        logging.info("→ Routing to: reject_model")
        return "reject_model"


# ═════════════════════════════════════════════════════════════════════════════
# TASK 9a – Model Registration (accuracy ≥ 0.80)
# ═════════════════════════════════════════════════════════════════════════════
def register_model(**context):
    """
    Register the approved model in the MLflow Model Registry.
    """
    logging.info("─── Task 9a: Model Registration ───")

    run_id   = context["ti"].xcom_pull(task_ids="train_model", key="mlflow_run_id")
    accuracy = context["ti"].xcom_pull(task_ids="evaluate_model", key="accuracy")
    hp       = _get_hyperparams(context)

    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    model_name = "TitanicSurvivalModel"

    # Create registered model if it doesn't exist yet
    try:
        client.create_registered_model(
            name=model_name,
            description="Titanic survival prediction model — auto-registered by Airflow DAG",
        )
        logging.info("Created registered model: %s", model_name)
    except Exception:
        logging.info("Registered model '%s' already exists — skipping creation.", model_name)

    # Register the specific run's model artifact
    model_uri  = f"runs:/{run_id}/model"
    model_version = client.create_model_version(
        name=model_name,
        source=model_uri,
        run_id=run_id,
        description=(
            f"Accuracy={accuracy:.4f}  model_type={hp['model_type']}  "
            f"n_estimators={hp['n_estimators']}  max_depth={hp['max_depth']}"
        ),
    )

    logging.info(
        "Model registered → name='%s'  version=%s  accuracy=%.4f",
        model_name, model_version.version, accuracy,
    )


# ═════════════════════════════════════════════════════════════════════════════
# TASK 9b – Model Rejection (accuracy < 0.80)
# ═════════════════════════════════════════════════════════════════════════════
def reject_model(**context):
    """
    Log rejection reason to MLflow and record it locally.
    """
    logging.info("─── Task 9b: Model Rejection ───")

    run_id   = context["ti"].xcom_pull(task_ids="train_model", key="mlflow_run_id")
    accuracy = context["ti"].xcom_pull(task_ids="evaluate_model", key="accuracy")
    hp       = _get_hyperparams(context)

    rejection_reason = (
        f"Model REJECTED — accuracy={accuracy:.4f} is below the required threshold of 0.80.  "
        f"Config: model_type={hp['model_type']}, n_estimators={hp['n_estimators']}, "
        f"max_depth={hp['max_depth']}"
    )
    logging.warning(rejection_reason)

    # Tag the MLflow run so the rejection is visible in the UI
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("model_status",     "REJECTED")
        mlflow.set_tag("rejection_reason", rejection_reason)
        mlflow.log_param("registration_status", "not_registered")

    logging.info("MLflow run %s tagged as REJECTED.", run_id)


# ─────────────────────────────────────────────────────────────────────────────
# DAG Definition
# ─────────────────────────────────────────────────────────────────────────────
with DAG(
    dag_id="mlops_airflow_mlflow_pipeline",
    description=(
        "End-to-end Titanic survival pipeline: ingest → validate → "
        "parallel(handle_missing, feature_eng) → encode → train → "
        "evaluate → branch → register|reject"
    ),
    default_args=default_args,
    schedule_interval=None,          # Triggered manually for each experiment run
    catchup=False,
    tags=["mlops", "titanic", "mlflow"],
) as dag:

    # ── Task 2 ───────────────────────────────────────────────────────────────
    t_ingest = PythonOperator(
        task_id="ingest_data",
        python_callable=ingest_data,
    )

    # ── Task 3 ───────────────────────────────────────────────────────────────
    t_validate = PythonOperator(
        task_id="validate_data",
        python_callable=validate_data,
        retries=2,                        # Allows the intentional 1st failure to retry
        retry_delay=timedelta(seconds=10),
    )

    # ── Task 4a/4b  (parallel) ───────────────────────────────────────────────
    t_handle_missing = PythonOperator(
        task_id="handle_missing",
        python_callable=handle_missing,
    )

    t_feature_eng = PythonOperator(
        task_id="feature_eng",
        python_callable=feature_eng,
    )

    # ── Task 5 ───────────────────────────────────────────────────────────────
    t_encode = PythonOperator(
        task_id="encode_data",
        python_callable=encode_data,
    )

    # ── Task 6 ───────────────────────────────────────────────────────────────
    t_train = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
    )

    # ── Task 7 ───────────────────────────────────────────────────────────────
    t_evaluate = PythonOperator(
        task_id="evaluate_model",
        python_callable=evaluate_model,
    )

    # ── Task 8 ───────────────────────────────────────────────────────────────
    t_branch = BranchPythonOperator(
        task_id="branch_on_accuracy",
        python_callable=branch_on_accuracy,
    )

    # ── Task 9a ──────────────────────────────────────────────────────────────
    t_register = PythonOperator(
        task_id="register_model",
        python_callable=register_model,
    )

    # ── Task 9b ──────────────────────────────────────────────────────────────
    t_reject = PythonOperator(
        task_id="reject_model",
        python_callable=reject_model,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # Task Dependencies (acyclic – see module docstring for ASCII graph)
    # ─────────────────────────────────────────────────────────────────────────
    #
    # ingest_data
    #   → validate_data
    #       → handle_missing  ─┐
    #       → feature_eng     ─┤  (parallel)
    #                          ↓
    #                       encode_data
    #                          → train_model
    #                              → evaluate_model
    #                                  → branch_on_accuracy
    #                                      → register_model
    #                                      → reject_model
    #
    t_ingest >> t_validate
    t_validate >> [t_handle_missing, t_feature_eng]   # fan-out = parallel execution
    [t_handle_missing, t_feature_eng] >> t_encode     # fan-in  = join after parallel
    t_encode >> t_train >> t_evaluate >> t_branch
    t_branch >> [t_register, t_reject]
