#!/usr/bin/env python3

"""
Supervised heatwave detection training with XGBoost, using labelled data from unsupervised phase.
Logs model and metrics to MLflow and saves locally.
"""
# === Standard libs ===
import argparse
import os
import pickle

# === Data & ML ===
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve

# === Tracking & IO ===
import mlflow
import mlflow.xgboost
from mlflow.models.signature import infer_signature

import boto3
from botocore.client import Config


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a supervised XGBoost model for heatwave detection using labelled data."
    )

    # S3 / data
    parser.add_argument(
        "--input-bucket",
        type=str,
        default=os.getenv("INPUT_BUCKET", "data-files"),
        help="S3 bucket for labelled input data (default: from env INPUT_BUCKET or 'data-files').",
    )
    parser.add_argument(
        "--input-key",
        type=str,
        default=os.getenv("INPUT_KEY", "labelled_data.csv"),
        help="S3 object key for labelled input data (default: from env INPUT_KEY or 'labelled_data.csv').",
    )
    parser.add_argument(
        "--local-input",
        type=str,
        default="~/labelled_data.csv",
        help="Local path to cache labelled data.",
    )

    # Model / training
    parser.add_argument(
        "--test-size",
        type=float,
        default=float(os.getenv("TEST_SIZE", 0.2)),
        help="Fraction of data for test set (default: from env TEST_SIZE or 0.2).",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=float(os.getenv("VAL_SIZE", 0.2)),
        help="Fraction of train data for validation (default: from env VAL_SIZE or 0.2).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=int(os.getenv("MAX_DEPTH", 6)),
        help="Max depth for XGBoost trees (default: from env MAX_DEPTH or 6).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=float(os.getenv("LEARNING_RATE", 0.1)),
        help="Learning rate for XGBoost (default: from env LEARNING_RATE or 0.1).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=int(os.getenv("N_ESTIMATORS", 100)),
        help="Number of boosting rounds (default: from env N_ESTIMATORS or 100).",
    )
    parser.add_argument(
        "--scale-pos-weight",
        type=float,
        default=float(os.getenv("SCALE_POS_WEIGHT", 1.0)),
        help="Scale positive class weight for imbalance (default: from env SCALE_POS_WEIGHT or 1.0).",
    )
    parser.add_argument(
        "--features",
        type=str,
        default=os.getenv("FEATURES", "max_temp,max_humidity,max_wind_speed"),
        help="Comma-separated feature names (default: from env FEATURES).",
    )

    # General / debug
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.getenv("SEED", 42)),
        help="Random seed for reproducibility (default: from env SEED or 42).",
    )

    return parser.parse_args()


def seed_everything(seed):
    np.random.seed(seed)


def load_labelled_data(args, s3):
    # Download from S3
    print(f"Downloading {args.input_key} from {args.input_bucket} to {args.local_input}")
    s3.download_file(args.input_bucket, args.input_key, args.local_input)

    # Load into DataFrame
    df = pd.read_csv(args.local_input)
    print(f"Labelled dataset loaded with shape {df.shape}")

    # Validate required columns
    feature_names = [f.strip() for f in args.features.split(",")]
    required_cols = feature_names + ["extreme_weather"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in labelled dataset: {missing}")

    return df, feature_names


def prepare_data(args, df, feature_names):
    X = df[feature_names]  # DataFrame
    y = df["extreme_weather"].astype(int)

    # Split: train/val/test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=args.val_size, random_state=args.seed, stratify=y_temp
    )

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # DMatrix on numpy arrays (no feature names)
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval   = xgb.DMatrix(X_val,   label=y_val)
    dtest  = xgb.DMatrix(X_test,  label=y_test)

    # X_test_np is already a numpy array; no need to convert again
    return dtrain, dval, dtest, X_test, y_test


def train_xgboost(args, dtrain, dval):
    params = {
        "objective": "binary:logistic",
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "scale_pos_weight": args.scale_pos_weight,
        "eval_metric": "auc",
        "seed": args.seed,
    }

    evals = [(dtrain, "train"), (dval, "val")]
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=args.n_estimators,
        evals=evals,
        early_stopping_rounds=10,
        verbose_eval=True,
    )

    return model


def evaluate_model(model, dtest, X_test, y_test):
    # Predictions
    y_pred_prob = model.predict(dtest)
    y_pred = (y_pred_prob > 0.5).astype(int)

    # Metrics
    auc = roc_auc_score(y_test, y_pred_prob)
    report = classification_report(y_test, y_pred, output_dict=True)

    print(f"AUC: {auc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    return auc, report


def main():
    args = parse_args()
    seed_everything(args.seed)

    # MLflow setup
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    mlflow.set_tracking_uri(tracking_uri)
    experiment_id = mlflow.set_experiment("era5_heatwave_example_supervised")
    print(f"MLflow Tracking server {tracking_uri} set up")
    print(f"Experiment ID: {experiment_id}")

    # The Kubeflow user who started the job, from .env. Without it, MLflow shows the LUMI account
    # that ran the job, e.g. the project's robot account.
    user = os.getenv("TRAINJOB_USER")
    with mlflow.start_run(tags={"mlflow.user": user} if user else None):
        # Log hyperparams
        mlflow.log_param("test_size", args.test_size)
        mlflow.log_param("val_size", args.val_size)
        mlflow.log_param("max_depth", args.max_depth)
        mlflow.log_param("learning_rate", args.learning_rate)
        mlflow.log_param("n_estimators", args.n_estimators)
        mlflow.log_param("scale_pos_weight", args.scale_pos_weight)
        mlflow.log_param("features", args.features)
        mlflow.log_param("seed", args.seed)

        # S3 client
        config = Config(
            signature_version=os.getenv("AWS_S3_SIGNATURE_VERSION"),
            region_name="auto",
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
            retries={"max_attempts": 3},
        )
        s3 = boto3.client(
            "s3",
            endpoint_url=os.getenv("S3_ENDPOINT_URL"),
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            config=config,
        )

        # Load labelled data
        df, feature_names = load_labelled_data(args, s3)
        mlflow.log_param("input_shape", df.shape)

        # Prepare data
        dtrain, dval, dtest, X_test, y_test = prepare_data(args, df, feature_names)

        # Train model
        model = train_xgboost(args, dtrain, dval)

        # Evaluate
        auc, report = evaluate_model(model, dtest, X_test, y_test)
        mlflow.log_metric("auc", auc)
        mlflow.log_metric("precision", report["1"]["precision"])
        mlflow.log_metric("recall", report["1"]["recall"])
        mlflow.log_metric("f1_score", report["1"]["f1-score"])

        # Save model locally
        model_path = "./xgboost_model.json"
        model.save_model(model_path)
        print(f"Model saved locally to {model_path}")

        # Log to MLflow
        model_signature = infer_signature(X_test, model.predict(dtest))
        mlflow.xgboost.log_model(
            model,
            "model",
            registered_model_name="Supervised-Heatwave-Detector",
            signature=model_signature,
            input_example=X_test[:1],   # shape (1, 3) DataFrame with column names
        )

        # Log local model as artifact
        mlflow.log_artifact(model_path)
        print("Model logged to MLflow")


if __name__ == "__main__":
    main()