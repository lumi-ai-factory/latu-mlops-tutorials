#!/usr/bin/env python3
#
# Example Kubeflow Pipeline demonstrating how to:
# 1. Fetch and preprocess ERA5 data.
# 2. Store the processed dataset in LUMI-O.
# 3. Launch remote unsupervised training on LUMI using the Kubeflow Trainer runtime `remote`.
# 4. Launch remote supervised training on LUMI.
# 5. Deploy the resulting model to KServe.
#
# Prerequisites:
# - Configure Kubernetes Secrets using the project setup instructions.
# - Complete the ERA5 and LUMI-O notebook examples.
# - Push the Slurm scripts and training scripts to LUMI-O.
#
# To run this pipeline:
# 1. Save this file as `202_ERA5-full-example-pipeline.py`.
# 2. Compile it by running `python3 202_ERA5-full-example-pipeline.py`
# 3. Upload the generated YAML to the Kubeflow Pipelines UI.
# 4. Start a run and observe the progress in KFP UI.
#


import datetime
from typing import List

from kfp import compiler, kubernetes
from kfp import dsl
from kfp.dsl import ExitHandler, component, pipeline
from kfp.kubernetes import mount_pvc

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
    packages_to_install=["requests"]
)
def fetch_era5_data(data_url: str,  out_path: str):
    import requests
    from pathlib import Path

    out_path = Path(out_path)
    response = requests.get(data_url, stream=True)
    response.raise_for_status()
    with open(out_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)

                
@component(
    base_image="python:3.9",
    packages_to_install=["pandas", "numpy"]
)
def process_data(in_path: str, out_path: str):
    import numpy as np
    import pandas as pd

    def saturation_vapor_pressure(T):
        return 6.112 * np.exp((17.62 * T) / (243.12 + T))

    # The raw file is several GB, so read it a million rows at a time and keep only the daily
    # maxima of each chunk. Memory use stays small, whatever the size of the file.
    columns = {"valid_time", "time", "latitude", "longitude", "t2m", "d2m", "u10", "v10"}
    daily_parts = []
    for chunk in pd.read_csv(in_path, usecols=lambda c: c in columns, chunksize=1_000_000):
        # Prefer a prespecified time column for resampling
        time_column = next((c for c in ("valid_time", "time") if c in chunk.columns), None)
        if time_column is None:
            raise ValueError("CSV input must contain a 'valid_time' or 'time' column for resampling")
        missing_columns = sorted(columns - {"valid_time", "time"} - set(chunk.columns))
        if missing_columns:
            raise ValueError(f"CSV input is missing required columns: {missing_columns}")

        temperature = chunk["t2m"] - 273.15
        dewpoint = chunk["d2m"] - 273.15
        values = pd.DataFrame({
            "latitude": chunk["latitude"],
            "longitude": chunk["longitude"],
            time_column: pd.to_datetime(chunk[time_column], errors="coerce").dt.floor("D"),
            "max_temp": temperature,
            "max_humidity": 100 * (saturation_vapor_pressure(dewpoint) / saturation_vapor_pressure(temperature)),
            "max_wind_speed": np.sqrt(chunk["u10"] ** 2 + chunk["v10"] ** 2),
        })
        daily_parts.append(values.groupby(["latitude", "longitude", time_column]).max())

    # A day split between two chunks is in both of them: the maximum of their maxima is the day's maximum
    df_daily = pd.concat(daily_parts).groupby(level=["latitude", "longitude", time_column]).max()

    df_daily = df_daily.dropna().reset_index()
    if df_daily.empty:
        raise ValueError("Processed DataFrame is empty.")
    df_daily.to_csv(out_path, index=False)
    print(f"Saving processed data to: {out_path}")


@component(
    base_image="python:3.9",
    packages_to_install=["boto3<1.36.0"]
)
def push_to_lumi_o(bucket: str, key: str, in_path: str):
    
    import os
    from pathlib import Path

    import boto3
    from botocore.client import Config

    in_path = Path(in_path)

    # Set up env vars
    endpoint = os.environ["S3_ENDPOINT_URL"]
    aws_access_key_id = os.environ["AWS_ACCESS_KEY_ID"]
    aws_secret_access_key = os.environ["AWS_SECRET_ACCESS_KEY"]
    aws_config = os.environ["AWS_S3_SIGNATURE_VERSION"]

    # Ensure the file exists and is not empty
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"File not found: {in_path}")
    if os.path.getsize(in_path) == 0:
        raise ValueError(f"File is empty: {in_path}")

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        config=Config(signature_version=aws_config),
    )
    
    s3.upload_file(in_path, bucket, key)

    
@component(
    base_image="python:3.9",
    packages_to_install=["kubernetes"]
)
def create_pvc(
    run_id: str,
    access_modes: List[str],
    size: str,
    storage_class_name: str = '',
) -> str:
    """Create the run's own PVC, era5-data-<run id>, and return its name."""
    from kubernetes import client, config

    config.load_incluster_config()
    with open("/var/run/secrets/kubernetes.io/serviceaccount/namespace") as f:
        namespace = f.read().strip()

    pvc_name = f"era5-data-{run_id}"
    pvc_body = client.V1PersistentVolumeClaim(
        metadata=client.V1ObjectMeta(name=pvc_name),
        spec=client.V1PersistentVolumeClaimSpec(
            access_modes=access_modes,
            resources=client.V1ResourceRequirements(requests={'storage': size}),
            storage_class_name=storage_class_name or None,
        ),
    )
    client.CoreV1Api().create_namespaced_persistent_volume_claim(namespace=namespace, body=pvc_body)
    print(f"Created PVC {pvc_name} in namespace {namespace}")
    return pvc_name


@component(
    base_image="python:3.9",
    packages_to_install=["kubernetes"]
)
def delete_pvc(run_id: str):
    """
    Delete the run's PVC. The pipeline runs this twice: right after the data is in LUMI-O,
    and when the run ends, also if it failed, so a failed run does not leave its PVC behind.
    """
    from kubernetes import client, config
    from kubernetes.client.rest import ApiException

    config.load_incluster_config()
    with open("/var/run/secrets/kubernetes.io/serviceaccount/namespace") as f:
        namespace = f.read().strip()

    pvc_name = f"era5-data-{run_id}"  # the same name as in create_pvc
    v1 = client.CoreV1Api()

    try:
        v1.delete_namespaced_persistent_volume_claim(pvc_name, namespace)
        print(f"Deleted PVC {pvc_name} in namespace {namespace}")
    except ApiException as e:
        # Already deleted earlier in the run, or never created because the run failed before that
        if e.status != 404:
            raise
        print(f"PVC {pvc_name} does not exist, nothing to delete")


@component(
    base_image="python:3.9",
    packages_to_install=["kubeflow", "boto3<1.36.0"]
)
def train_model(slurm_script: str, training_script: str, credentials: str, user: str):

    from kubeflow.trainer import TrainerClient, CustomTrainer
    from kubeflow.trainer.options import Annotations

    client = TrainerClient()

    # The Trainer pod submits the Slurm job to LUMI via FirecREST.
    job_id = client.train(
        runtime=client.get_runtime("remote"),
        trainer=CustomTrainer(
            func = lambda *args, **kwargs: None,
            num_nodes=1,
            resources_per_node={"cpu": 1,
                                "memory": "1Gi"}
        ),
        options=[
            Annotations({
                "remote.trainer.kubeflow.org/slurm-uri": slurm_script,
                "remote.trainer.kubeflow.org/script-uri": training_script,
                # The credential Secret: the job runs on LUMI as its owner (you, or the robot account)
                "remote.trainer.kubeflow.org/credentials": credentials,
                # The user who starts the job: names the job's folder on LUMI
                "remote.trainer.kubeflow.org/user": user,
            })
        ],
    )
    
    client.wait_for_job_status(job_id, status={"Complete"}, timeout=7200)
    
    print(f"Training job finished: {job_id}")

    
@component(
    base_image="python:3.10",
    packages_to_install=["mlflow", "kubernetes"]
)
def deploy_to_kserve(
    isvc_name: str,
    kserve_sa: str,
):
    import os

    import mlflow
    from mlflow.tracking import MlflowClient

    from kubernetes import client as k8s_client
    from kubernetes import config

    with open(
        "/var/run/secrets/kubernetes.io/serviceaccount/namespace"
    ) as f:
        namespace = f.read().strip()

    config.load_incluster_config()

    # Short-lived token for the project's MLflow
    token_request = k8s_client.AuthenticationV1TokenRequest(
        spec=k8s_client.V1TokenRequestSpec(audiences=["kubeflow-mlflow"], expiration_seconds=3600)
    )
    os.environ["MLFLOW_TRACKING_TOKEN"] = k8s_client.CoreV1Api().create_namespaced_service_account_token(
        "mlflow-client", namespace, token_request
    ).status.token

    mlflow_experiment_name = "era5_heatwave_example_supervised"

    mlflow_tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(mlflow_tracking_uri)

    client = MlflowClient()

    experiment = client.get_experiment_by_name(mlflow_experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{mlflow_experiment_name}' not found")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=1,
    )

    if not runs:
        raise ValueError(f"No runs found for experiment '{mlflow_experiment_name}'")

    run_id = runs[0].info.run_id
    print(f"Latest run ID: {run_id}")

    run = client.get_run(run_id)

    artifact_uri = run.info.artifact_uri
    print(f"Artifact URI: {artifact_uri}")
    
    # Strip the mlflow-artifacts: scheme and construct real S3 URI
    # (MLflow stores the artifacts under s3://<MLflow bucket>/<namespace>/)
    artifact_path = artifact_uri.replace("mlflow-artifacts:", "").lstrip("/")
    model_uri = f"s3://{os.environ['MLFLOW_BUCKET']}/{namespace}/{artifact_path}/model"
    print(f"Model URI: {model_uri}")

    custom_api = k8s_client.CustomObjectsApi()

    isvc_manifest = {
        "apiVersion": "serving.kserve.io/v1beta1",
        "kind": "InferenceService",
        "metadata": {
            "name": isvc_name, 
            "namespace": namespace, 
        },
        "spec": {
            "predictor": {
                "labels": {
                    "sidecar.istio.io/inject": "false"
                },
                "serviceAccountName": kserve_sa,
                "model": {
                    "protocolVersion": "v2",
                    "modelFormat": {"name": "mlflow"},
                    "storageUri": model_uri,
                    "runtime": "kserve-mlserver",
                    "resources": {
                        "requests": {
                            "memory": "2Gi",
                            "cpu": "0.5"
                        },
                        "limits": {
                            "memory": "4Gi",
                            "cpu": "1"
                        }
                    },
                }
            }
        },
    }

    group, version, plural = "serving.kserve.io", "v1beta1", "inferenceservices"

    try:
        custom_api.patch_namespaced_custom_object(
            group=group, version=version, namespace=namespace,
            plural=plural, name=isvc_name, body=isvc_manifest,
        )
        print(f"Updated InferenceService '{isvc_name}'")
        
    except k8s_client.exceptions.ApiException as e:
        if e.status == 404:
            # Doesn't exist yet — create it
            custom_api.create_namespaced_custom_object(
                group=group, version=version, namespace=namespace,
                plural=plural, body=isvc_manifest,
            )
            print(f"Created InferenceService '{isvc_name}'")
        else:
            raise
        # To be continued: wait for the InferenceService to be ready here and as next step, run a test prediction against it to verify the deployment. This is left out for now for simplicity, but would be important in a real production pipeline.


@pipeline(
    name="era5-example-pipeline",
    description="Fetch ERA5 data, process it, push it to LUMI-O, train models on LUMI, and deploy the resulting model to KServe."
)
def era5_pipeline(
    credentials: str = "<lumi-robot or your credential Secret lumi-...>",  # yours is printed in 01_Credentials.ipynb
    user: str = "<your-kubeflow-username>",  # printed in 01_Credentials.ipynb, names your folder on LUMI
    data_url: str = (
        "https://462001101.lumidata.eu/era5-public/"
        "era5_2025_raw.csv"
    ),
):

    # Update these bucket names to match your LUMI-O configuration.
    train_bucket = "<your-training-bucket-name>"
    data_bucket = "<your-data-bucket-name>"

    # A full year of data, in its own file: data.csv holds the one month that notebook 103 and pipeline 201 train on
    data_file = "data_full_year.csv"

    slurm_script = (
        f"s3://{train_bucket}/slurm_script_202_unsupervised.sh"
    )
    training_script = (
        f"s3://{train_bucket}/detect-heatwaves-training.py"
    )

    slurm_script_supervised = (
        f"s3://{train_bucket}/slurm_script_202_supervised.sh"
    )
    training_script_supervised = (
        f"s3://{train_bucket}/supervised-heatwave-detector.py"
    )
    
    raw_data_path = "/data/era5.csv"
    processed_data_path = "/data/processed.csv"

    isvc_name = "model"
    kserve_sa = "kserve-sa"

    # Every run gets its own PVC, named after the run: runs don't share it or leave it to the next run
    run_id = dsl.PIPELINE_JOB_ID_PLACEHOLDER

    # Deletes the run's PVC when the run ends, also if a step fails
    cleanup_task = delete_pvc(run_id=run_id)
    cleanup_task.set_caching_options(False)

    with ExitHandler(exit_task=cleanup_task):
        pvc_task = create_pvc(
            run_id=run_id,
            access_modes=["ReadWriteOnce"],
            size="10Gi",
            storage_class_name="standard-csi",
        )
        pvc_task.set_caching_options(False)

        fetch_task = fetch_era5_data(data_url=data_url, out_path=raw_data_path)
        fetch_task.set_caching_options(False)
        fetch_task.set_memory_request("512Mi")
        fetch_task.set_memory_limit("1Gi")
        fetch_task.set_cpu_request("1")
        fetch_task.set_cpu_limit("2")
        mount_pvc(fetch_task, pvc_name=pvc_task.output, mount_path="/data")

        process_task = process_data(in_path=raw_data_path, out_path=processed_data_path).after(fetch_task)
        process_task.set_caching_options(False)
        process_task.set_memory_request("2Gi")
        process_task.set_memory_limit("4Gi")
        process_task.set_cpu_request("1")
        process_task.set_cpu_limit("2")
        mount_pvc(process_task, pvc_name=pvc_task.output, mount_path="/data")

        push_clean_task = push_to_lumi_o(bucket=data_bucket, key=data_file, in_path=processed_data_path).after(process_task)

        attach_aws_secret(push_clean_task, credentials)

        push_clean_task.set_caching_options(False)
        push_clean_task.set_memory_request("512Mi")
        push_clean_task.set_memory_limit("1Gi")
        push_clean_task.set_cpu_request("1")
        push_clean_task.set_cpu_limit("2")

        mount_pvc(push_clean_task, pvc_name=pvc_task.output, mount_path="/data")

        # The data is in LUMI-O now: free the PVC before the long training on LUMI
        delete_task = delete_pvc(run_id=run_id).after(push_clean_task)
        delete_task.set_caching_options(False)

        train_task = train_model(
            slurm_script=slurm_script,
            training_script=training_script,
            credentials=credentials,
            user=user,
        ).after(push_clean_task)

        train_task.set_caching_options(False)

        ### Below we move into next step of the process. We use the labelled dataset created in the previous steps to train a supervised model which should improve the performance of the model.
        ### It is trained in LUMI supercomputer using the Kubeflow Trainer runtime `remote` like we did before. We are reusing the functions defined for the previous stage but use different parameters.

        supervised_train_task = train_model(
            slurm_script=slurm_script_supervised,
            training_script=training_script_supervised,
            credentials=credentials,
            user=user,
        ).after(train_task)

        supervised_train_task.set_caching_options(False)

        ### Below is the third step: deploy supervised model into KServe.
        ### The deployment component fetches the latest run from MLflow Tracking Server, extracts the S3 URI for the tracked model, and creates or updates a KServe InferenceService with that model.

        deploy_task = deploy_to_kserve(
            isvc_name=isvc_name,
            kserve_sa=kserve_sa,
        ).after(supervised_train_task)

        # The project's MLflow address and its LUMI-O bucket
        kubernetes.use_config_map_as_env(deploy_task, "mlflow-client", {"MLFLOW_TRACKING_URI": "MLFLOW_TRACKING_URI"})
        kubernetes.use_secret_as_env(deploy_task, "mlflow-server-secret", {"MLFLOW_BUCKET": "MLFLOW_BUCKET"})

        deploy_task.set_caching_options(False)

if __name__ == "__main__":
    # Compile the pipeline into a YAML file
    compiler.Compiler().compile(era5_pipeline, '202_ERA5-full-example-pipeline.yaml')