#!/usr/bin/env python3

"""
Heatwave anomaly autoencoder training with MLflow logging, S3 I/O,
and reproducible artifacts (scaler + features).
"""
# === Standard libs ===
import argparse
import os

# === Data & ML ===
import numpy as np
import pandas as pd
import pickle

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler

# === Tracking & IO ===
import mlflow
import mlflow.pytorch
import mlflow.data
from mlflow.models.signature import infer_signature

import boto3
from botocore.client import Config



def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an autoencoder on ERA5 data for anomaly detection."
    )

    # S3 / data
    parser.add_argument(
        "--input-bucket",
        type=str,
        default=os.getenv("INPUT_BUCKET", "data-files"),
        help="S3 bucket for input data (default: from env INPUT_BUCKET or 'data-files').",
    )
    parser.add_argument(
        "--input-key",
        type=str,
        default=os.getenv("INPUT_KEY", "data.csv"),
        help="S3 object key for input data (default: from env INPUT_KEY or 'data.csv').",
    )
    parser.add_argument(
        "--output-key",
        type=str,
        default=os.getenv("OUTPUT_KEY", "labelled_data.csv"),
        help="S3 object key for output labelled data (default: from env OUTPUT_KEY or 'labelled_data.csv').",
    )
    parser.add_argument(
        "--local-input",
        type=str,
        default="~/",
        help="Local path used as cache for input data.",
    )
    parser.add_argument(
        "--local-output",
        type=str,
        default="~/",
        help="Local path where labelled data is saved.",
    )

    # Model / training
    parser.add_argument(
        "--epochs",
        type=int,
        default=int(os.getenv("EPOCHS", 20)),
        help="Number of training epochs (default: from env EPOCHS or 20).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("BATCH_SIZE", 256)),
        help="Mini‑batch size for training (default: from env BATCH_SIZE or 256).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=float(os.getenv("LR", 0.001)),
        help="Learning rate for Adam optimizer (default: from env LR or 0.001).",
    )
    parser.add_argument(
        "--features",
        type=str,
        default=os.getenv(
            "FEATURES", "max_temp,max_humidity,max_wind_speed"
        ),
        help=(
            "Comma‑separated feature names to use for training "
            "(default: from env FEATURES or 'max_temp,max_humidity,max_wind_speed')."
        ),
    )
    parser.add_argument(
        "--threshold-percentile",
        type=float,
        default=float(os.getenv("THRESHOLD_PERCENTILE", 95.0)),
        help="Percentile used as anomaly threshold (default: from env THRESHOLD_PERCENTILE or 95.0).",
    )

    # General / debug
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.getenv("SEED", 42)),
        help="Random seed for reproducibility (default: from env SEED or 42).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"),
        help="Device to train on (default: from env DEVICE or auto‑detect).",
    )

    return parser.parse_args()


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def load_data(args, s3):
    # 1. Download from S3
    print(f"Downloading {args.input_key} from {args.input_bucket} to {args.local_input}")
    s3.download_file(args.input_bucket, args.input_key, args.local_input)

    # 2. Load into DataFrame
    df = pd.read_csv(args.local_input)
    print(f"Dataset loaded with shape {df.shape}")

    # 3. Validate required features exist
    feature_names = [f.strip() for f in args.features.split(",")]
    missing = [f for f in feature_names if f not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    return df, feature_names


def build_dataloader(args, feature_names, df):
    # 1. Scale features
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df[feature_names])
    X = torch.FloatTensor(scaled_data)

    # 2. Create dataset and loader
    dataset = TensorDataset(X)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )

    return loader, X, scaler


class Autoencoder(nn.Module):
    def __init__(self, input_size):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_size),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


def train_model(args, model, dataloader, device):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    model.train()

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        num_batches = 0

        for batch in dataloader:
            x = batch[0].to(device)

            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, x)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches
        print(f"Epoch {epoch + 1}/{args.epochs}, Loss: {avg_loss:.6f}")
        mlflow.log_metric("loss", avg_loss, step=epoch)


def score_anomalies(args, model, X, device):
    model.eval()
    with torch.no_grad():
        X_device = X.to(device)
        recon = model(X_device).cpu()
        mse = torch.mean((X - recon)**2, dim=1).numpy()

        df = pd.read_csv(args.local_input)
        df["anomaly_score"] = mse
        df["extreme_weather"] = mse > np.percentile(mse, args.threshold_percentile)

    threshold = float(np.percentile(mse, args.threshold_percentile))
    mlflow.log_metric("anomaly_threshold", threshold)
    mlflow.log_metric("extreme_fraction", float(df["extreme_weather"].mean()))

    df.to_csv(args.local_output, index=False)
    print(f"Labelled data saved to {args.local_output}")

    return df


def main():
    args = parse_args()
    seed_everything(args.seed)

    # 1. MLflow setup
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    os.environ["MLFLOW_TRACKING_USERNAME"] = os.getenv("MLFLOW_TRACKING_USERNAME")
    os.environ["MLFLOW_TRACKING_PASSWORD"] = os.getenv("MLFLOW_TRACKING_PASSWORD")
    mlflow.set_tracking_uri(tracking_uri)
    experiment_id = mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME"))
    print(f"MLflow Tracking server {tracking_uri} set up")
    print(f"Experiment ID: {experiment_id}")

    with mlflow.start_run():
        # Log hyperparams
        mlflow.log_param("epochs", args.epochs)
        mlflow.log_param("batch_size", args.batch_size)
        mlflow.log_param("learning_rate", args.lr)
        mlflow.log_param("optimizer", "Adam")
        mlflow.log_param("threshold_percentile", float(args.threshold_percentile))
        mlflow.log_param("features", args.features)
        mlflow.log_param("device", args.device)
        mlflow.log_param("seed", args.seed)

        # 2. S3 client
        config = Config(
            signature_version="s3v4",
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

        # 3. Load data
        df, feature_names = load_data(args, s3)
        mlflow.log_param("input_size", len(feature_names))

        # 3.5 VersionControl Dataset
        dataset_source_url = (
            f"s3://{args.input_bucket}/{args.input_key}" 
        )
        dataset = mlflow.data.from_pandas(
            df,
            source=dataset_source_url,
            name=f"dataset from LUMI-O",
            targets=None,
        )
        mlflow.log_input(dataset, context="training")

        # 4. Build model and dataloader
        input_size = len(feature_names)
        model = Autoencoder(input_size=input_size).to(args.device)
        dataloader, X, scaler = build_dataloader(args, feature_names, df)

        # 5. Train model
        print("Model defined, moved to training...")
        train_model(args, model, dataloader, args.device)

        # 6. Score anomalies and save
        df_with_labels = score_anomalies(args, model, X, args.device)

        # 7. Save/log model and scaler
        mlflow.pytorch.save_model(model, "./model")
        
        model_signature = infer_signature(df[['max_temp', 'max_humidity', 'max_wind_speed']])
        
        mlflow.pytorch.log_model(
                    model,
                    "model",
                    registered_model_name="ERA5-model",
                    signature=model_signature,
                )

        scaler_path = "./scaler.pkl"
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        mlflow.log_artifact(scaler_path)
        print(f"Trained model and scaler saved and logged to MLflow (scaler: {scaler_path})")

        # 8. Upload to S3
        print("Pushing labelled dataset to LUMI-O...")
        s3.upload_file(args.local_output, args.input_bucket, args.output_key)
        s3.upload_file(scaler_path, args.input_bucket, scaler_path)
        print("Labelled dataset pushed to LUMI‑O successfully")


if __name__ == "__main__":
    main()
