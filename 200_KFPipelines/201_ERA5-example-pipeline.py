#!/usr/bin/env python3
#
# This example processes a small ERA5 dataset (January 2025) and demonstrates
# a kubeflow Pipeline that runs training remotely on LUMI using the custom Trainer runtime `remote`:
#
# 1. Fetch and preprocess ERA5 data.
# 2. Upload the processed dataset to LUMI-O.
# 3. Launch remote training on LUMI
#    with tracking to the project's MLflow.
#
# Prerequisites:
# - Configure Kubernetes Secrets using `01_Credentials.ipynb`.
# - Complete the notebooks in `100_Notebook_ERA5-example` and `200_LUMI-O-update-files.ipynb`.
# - Update the S3 object names in the pipeline definition. No other changes to script are required.
#
# To run this pipeline:
# 1. Save this file as `201_ERA5-example-pipeline.py`.
# 2. Compile it by running `python3 201_ERA5-example-pipeline.py`.
# 3. Upload the generated YAML to the Kubeflow Pipelines UI and start a run.
# 4. Observe the process in KFP UI.
#


from kfp import compiler
from kfp.dsl import Input, Output, Dataset, component, pipeline

from pathlib import Path
import base64
import sys

repo_root = Path(__file__).resolve().parent.parent  # so the pipeline compiles from any folder
sys.path.insert(0, str(repo_root))

from utils.kfp import (
    attach_aws_secret,
)


@component(
    base_image="python:3.9",
    packages_to_install=["requests"],
)
def fetch_era5_data(data_url: str, output_data: Output[Dataset]):
    import requests

    response = requests.get(data_url)
    response.raise_for_status()

    with open(output_data.path, "wb") as f:
        f.write(response.content)


@component(
    base_image="python:3.9",
    packages_to_install=["pandas", "numpy"],
)
def process_data(input_data: Input[Dataset], output_data: Output[Dataset]):
    import pandas as pd
    import numpy as np

    df = pd.read_csv(input_data.path)

    if "valid_time" in df.columns:
        time_column = "valid_time"
    elif "time" in df.columns:
        time_column = "time"
    else:
        raise ValueError(
            "CSV input must contain a 'valid_time' or 'time' column for resampling"
        )

    df[time_column] = pd.to_datetime(df[time_column], errors="coerce")

    if df[time_column].isna().all():
        raise ValueError(
            f"Unable to parse any datetime values from column '{time_column}'"
        )

    df.set_index(time_column, inplace=True)

    required_columns = [
        "t2m",
        "d2m",
        "u10",
        "v10",
        "latitude",
        "longitude",
    ]
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"CSV input is missing required columns: {missing_columns}"
        )

    df["temperature_celcius"] = df["t2m"] - 273.15
    df["dewpoint_celcius"] = df["d2m"] - 273.15

    def saturation_vapor_pressure(T):
        return 6.112 * np.exp((17.62 * T) / (243.12 + T))

    es_T = saturation_vapor_pressure(df["temperature_celcius"])
    es_Td = saturation_vapor_pressure(df["dewpoint_celcius"])

    df["relative_humidity"] = 100 * (es_Td / es_T)
    df["wind_speed"] = np.sqrt(df["u10"] ** 2 + df["v10"] ** 2)

    df_daily = df.groupby(["latitude", "longitude"]).resample("1D").agg(
        {
            "temperature_celcius": "max",
            "relative_humidity": "max",
            "wind_speed": "max",
        }
    )

    df_daily = (
        df_daily.rename(
            columns={
                "temperature_celcius": "max_temp",
                "relative_humidity": "max_humidity",
                "wind_speed": "max_wind_speed",
            }
        )
        .dropna()
        .reset_index()
    )

    if df_daily.empty:
        raise ValueError("Processed DataFrame is empty.")

    df_daily.to_csv(output_data.path, index=False)
    print(f"Saving processed data to: {output_data.path}")


@component(
    base_image="python:3.9",
    packages_to_install=["boto3<1.36.0"],
)
def push_to_lumi_o(input_data: Input[Dataset], bucket: str, key: str):
    import os

    import boto3
    from botocore.client import Config

    endpoint = os.environ["S3_ENDPOINT_URL"]
    aws_access_key_id = os.environ["AWS_ACCESS_KEY_ID"]
    aws_secret_access_key = os.environ["AWS_SECRET_ACCESS_KEY"]
    aws_config = os.environ["AWS_S3_SIGNATURE_VERSION"]

    if not os.path.exists(input_data.path):
        raise FileNotFoundError(f"File not found: {input_data.path}")

    if os.path.getsize(input_data.path) == 0:
        raise ValueError(f"File is empty: {input_data.path}")

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        config=Config(signature_version=aws_config),
    )

    s3.upload_file(input_data.path, bucket, key)


@component(
    base_image="python:3.9",
    packages_to_install=["kubeflow", "boto3<1.36.0"],
)
def train_model(slurm_script: str, training_script: str, credentials: str, user: str):
    from kubeflow.trainer import CustomTrainer, TrainerClient
    from kubeflow.trainer.options import Annotations

    client = TrainerClient()

    # The Trainer pod submits the Slurm job to LUMI via FirecREST.
    job_id = client.train(
        runtime=client.get_runtime("remote"),
        trainer=CustomTrainer(
            func=lambda *args, **kwargs: None,
            num_nodes=1,
            resources_per_node={
                "cpu": 1,
                "memory": "1Gi",
            },
        ),
        options=[
            Annotations(
                {
                    "remote.trainer.kubeflow.org/slurm-uri": slurm_script,
                    "remote.trainer.kubeflow.org/script-uri": training_script,
                    # The credential Secret: the job runs on LUMI as its owner (you, or the robot account)
                    "remote.trainer.kubeflow.org/credentials": credentials,
                    # The user who starts the job: names the job's folder on LUMI
                    "remote.trainer.kubeflow.org/user": user,
                }
            )
        ],
    )

    client.wait_for_job_status(
        job_id,
        status={"Complete"},
        timeout=3600,
    )

    print(f"Training job finished: {job_id}")


@pipeline(
    name="era5-pipeline-firecrest",
    description=(
        "Fetch ERA5 data, process it, push it to LUMI-O and "
        "train a model while tracking to MLflow."
    ),
)
def era5_pipeline(
    credentials: str = "<lumi-robot or your credential Secret lumi-...>",  # yours is printed in 01_Credentials.ipynb
    user: str = "<your-kubeflow-username>",  # printed in 01_Credentials.ipynb, names your folder on LUMI
    data_url: str = (
        "https://462001101.lumidata.eu/era5-public/"
        "era5_2025_m1_raw.csv"
    ),
):
    # Update these bucket names to match your LUMI-O configuration.
    train_bucket = "<your-training-bucket-name>"
    data_bucket = "<your-data-bucket-name>"

    data_file = "data.csv"
    slurm_script = (
        f"s3://{train_bucket}/slurm_script_201.sh"
    )
    training_script = (
        f"s3://{train_bucket}/detect-heatwaves-training.py"
    )

    fetch_task = fetch_era5_data(data_url=data_url)
    fetch_task.set_caching_options(False)
    fetch_task.set_memory_request("10Gi")
    fetch_task.set_memory_limit("15Gi")
    fetch_task.set_cpu_request("1")
    fetch_task.set_cpu_limit("2")

    process_task = process_data(
        input_data=fetch_task.outputs["output_data"]
    )
    process_task.set_caching_options(False)
    process_task.set_memory_request("10Gi")
    process_task.set_memory_limit("15Gi")
    process_task.set_cpu_request("1")
    process_task.set_cpu_limit("2")

    push_clean_task = push_to_lumi_o(
        input_data=process_task.outputs["output_data"],
        bucket=data_bucket,
        key=data_file,
    ).after(process_task)

    attach_aws_secret(push_clean_task, credentials)

    push_clean_task.set_caching_options(False)
    push_clean_task.set_memory_request("2Gi")
    push_clean_task.set_memory_limit("4Gi")
    push_clean_task.set_cpu_request("0.5")
    push_clean_task.set_cpu_limit("1")

    train_task = train_model(
        slurm_script=slurm_script,
        training_script=training_script,
        credentials=credentials,
        user=user,
    ).after(push_clean_task)

    train_task.set_caching_options(False)


if __name__ == "__main__":
    compiler.Compiler().compile(
        era5_pipeline,
        "201_ERA5-example-pipeline.yaml",
    )