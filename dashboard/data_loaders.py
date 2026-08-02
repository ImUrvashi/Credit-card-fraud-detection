"""Load dashboard data from local results or deploy_artifacts/."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DEPLOY_DIR = Path("deploy_artifacts")
# Use full results when available.
IS_DEPLOYED = DEPLOY_DIR.exists() and not Path("results/model_comparison.csv").exists()

if IS_DEPLOYED:
    MODELS_DIR = DEPLOY_DIR
    RESULTS_PATH = DEPLOY_DIR / "model_comparison.csv"
    SHAP_CACHE_DIR = DEPLOY_DIR / "shap_cache"
    EMBEDDING_CACHE_DIR = DEPLOY_DIR / "embedding_cache"
    VAL_PATH = DEPLOY_DIR / "val.csv"
    DATASET_SUMMARY_PATH = DEPLOY_DIR / "dataset_summary.json"
    LIVE_SIM_SEQUENCE_PATH = DEPLOY_DIR / "live_sim_sequence.csv"
else:
    MODELS_DIR = Path("models")
    RESULTS_PATH = Path("results/model_comparison.csv")
    SHAP_CACHE_DIR = Path("results/shap_cache")
    EMBEDDING_CACHE_DIR = Path("results/embedding_cache")
    VAL_PATH = Path("data/processed/val.csv")
    DATASET_SUMMARY_PATH = Path("results/dataset_summary.json")
    LIVE_SIM_SEQUENCE_PATH = Path("results/live_sim_sequence.csv")

PROCESSED_DIR = Path("data/processed")


def load_results() -> pd.DataFrame:
    df = pd.read_csv(RESULTS_PATH)
    df["run"] = df["model"] + "__" + df["strategy"]
    return df


def load_model(run_name: str):
    """Load the selected run, or the deployed best model."""
    if IS_DEPLOYED:
        return joblib.load(MODELS_DIR / "model.joblib")
    return joblib.load(MODELS_DIR / f"{run_name}.joblib")


def load_shap_cache(model_name: str) -> dict:
    return joblib.load(SHAP_CACHE_DIR / f"{model_name}.joblib")


def load_embedding_cache(method: str) -> dict:
    return joblib.load(EMBEDDING_CACHE_DIR / f"{method}.joblib")


def load_val_df() -> pd.DataFrame:
    return pd.read_csv(VAL_PATH)


def load_train_df() -> pd.DataFrame:
    """Load local training data."""
    return pd.read_csv(PROCESSED_DIR / "train.csv")


def load_test_df() -> pd.DataFrame:
    """Load local test data."""
    return pd.read_csv(PROCESSED_DIR / "test.csv")


def best_run_name(results_df: pd.DataFrame, model_name: str = None) -> str:
    """Return the top PR-AUC run, optionally for one model."""
    df = results_df if model_name is None else results_df[results_df["model"] == model_name]
    best_row = df.sort_values("pr_auc", ascending=False).iloc[0]
    return best_row["run"]


def default_fraud_row_position(shap_cache: dict, val_df: pd.DataFrame) -> int:
    """Find the first fraud row in the SHAP sample."""
    class_labels = val_df.loc[shap_cache["row_index"], "Class"].to_numpy()
    fraud_positions = np.where(class_labels == 1)[0]
    return int(fraud_positions[0]) if len(fraud_positions) else 0


def load_dataset_summary() -> dict:
    """Load precomputed dataset counts."""
    with open(DATASET_SUMMARY_PATH) as f:
        return json.load(f)


def load_live_sim_sequence() -> pd.DataFrame:
    """Load the transaction replay sequence."""
    return pd.read_csv(LIVE_SIM_SEQUENCE_PATH)
