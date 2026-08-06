#!/bin/bash
# This is an example Kubeflow pipeline that demonstrates how to fetch ERA5 data, process it, push it to LUMI-O, push training script into LUMI supercomputer, and train a model with LUMI while tracking to external MLflow Tracking Server.
# NOTE! This pipeline expects you have run Notebook examples from `100_Notebook_ERA5_example` to create and push the necessary SLURM script and training script to LUMI-O, and that you have the necessary secrets set up for LUMI-O, Firecrest and MLflow created by instructions in the README.md of `200_Advanced_ERA5_example` directory.
# NOTE! First step before running: alter the filenames in the pipeline-section at the bottom of the file to match the actual files you have in your LUMI-O bucket. The example assumes you have `slurm_script.sh` and `detect-heatwaves-training.py` in your bucket, but if you have different names, change those here.

# To run this pipeline, save it as era5_full_example_pipeline.py, compile it to a YAML file, and then upload it to your Kubeflow Pipelines UI.
# Example usage:
# 1. Save this code to 303_ERA5-full-example-pipeline.py
# 2. Compile the pipeline by running: python 303_ERA5-full-example-pipeline.py
# 3. Upload 303_ERA5-full-example-pipeline.yaml to Kubeflow Pipelines and run it

# This example collects full year 2025 ERA5 data and stores it into OpenShift PVC.
# This example uses Custom remote Trainer to run the training job on LUMI.


import datetime

from kfp import kubernetes, compiler
from kfp.dsl import If, Input, Output, Dataset, Model, component, pipeline
from kfp.kubernetes import mount_pvc, DeletePVC
from typing import List, NamedTuple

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
    import pandas as pd
    import numpy as np
    from pathlib import Path

    in_path = Path(in_path)
    out_path = Path(out_path)

    df = pd.read_csv(in_path)

    # Prefer a prespecified time column for resampling
    if 'valid_time' in df.columns:
        time_column = 'valid_time'
    elif 'time' in df.columns:
        time_column = 'time'
    else:
        raise ValueError("CSV input must contain a 'valid_time' or 'time' column for resampling")

    df[time_column] = pd.to_datetime(df[time_column], errors='coerce')
    if df[time_column].isna().all():
        raise ValueError(f"Unable to parse any datetime values from column '{time_column}'")

    df.set_index(time_column, inplace=True)

    required_columns = ['t2m', 'd2m', 'u10', 'v10', 'latitude', 'longitude']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV input is missing required columns: {missing_columns}")

    df['temperature_celcius'] = df['t2m'] - 273.15
    df['dewpoint_celcius'] = df['d2m'] - 273.15

    def saturation_vapor_pressure(T):
        return 6.112 * np.exp((17.62 * T) / (243.12 + T))

    es_T = saturation_vapor_pressure(df['temperature_celcius'])
    es_Td = saturation_vapor_pressure(df['dewpoint_celcius'])
    df['relative_humidity'] = 100 * (es_Td / es_T)
    df['wind_speed'] = np.sqrt(df['u10'] ** 2 + df['v10'] ** 2)

    df_daily = df.groupby(['latitude', 'longitude']).resample('1D').agg({
        'temperature_celcius': 'max',
        'relative_humidity': 'max',
        'wind_speed': 'max',
    })

    df_daily = df_daily.rename(columns={
        'temperature_celcius': 'max_temp',
        'relative_humidity': 'max_humidity',
        'wind_speed': 'max_wind_speed',
    }).dropna().reset_index()

    if not df_daily.empty:
        #df_daily.to_csv(output_data.path, index=False)
        df_daily.to_csv(out_path, index=False)
        print(f"Saving processed data to: {out_path}")
    else:
        raise ValueError("Processed DataFrame is empty.")


@component(
    base_image="python:3.9",
    packages_to_install=["boto3<1.36.0"]
)
def push_to_lumi_o(bucket: str, key: str, in_path: str):
    
    import boto3
    from botocore.client import Config
    import os
    from pathlib import Path

    in_path = Path(in_path)

    # Set up env vars
    endpoint = os.environ.get("endpoint")
    aws_access_key_id = os.environ.get("aws_access_key_id")
    aws_secret_access_key = os.environ.get("aws_secret_access_key")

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
        config=Config(signature_version="s3v4"),
    )
    s3.upload_file(in_path, bucket, key)

@component(
    base_image="python:3.9",
    packages_to_install=["kubernetes"]
)
def ensure_pvc(
    pvc_name: str,
    access_modes: List[str],
    size: str,
    storage_class_name: str = '',
    namespace: str = 'default'
) -> NamedTuple('Outputs', [('pvc_name', str), ('created', str)]):
    from kubernetes import client, config
    from kubernetes.client.rest import ApiException

    try:
        config.load_incluster_config()
    except Exception:
        config.load_kube_config()

    v1 = client.CoreV1Api()

    try:
        v1.read_namespaced_persistent_volume_claim(pvc_name, namespace)
        print(f"PVC {pvc_name} already exists in namespace {namespace}")
        return pvc_name, 'false'
    except ApiException as e:
        if e.status != 404:
            raise

    pvc_body = client.V1PersistentVolumeClaim(
        metadata=client.V1ObjectMeta(name=pvc_name),
        spec=client.V1PersistentVolumeClaimSpec(
            access_modes=access_modes,
            resources=client.V1ResourceRequirements(requests={'storage': size}),
            storage_class_name=storage_class_name or None,
        ),
    )
    v1.create_namespaced_persistent_volume_claim(namespace=namespace, body=pvc_body)
    print(f"Created PVC {pvc_name} in namespace {namespace}")
    return pvc_name, 'true'

@component(
    base_image="python:3.9",
    packages_to_install=["kubeflow", "boto3<1.36.0"]
)
def train_model(slurm_script: str, training_script: str):

    from kubeflow.trainer import TrainerClient, CustomTrainer
    from kubeflow.trainer.options import Annotations

    # Dummy train-function to please Kubeflow CustomTrainer logic. See comment in CustomerTrainer() -call below for more details.

    def train():
        print("")

    client = TrainerClient()
    for r in client.list_runtimes():
        print(" -", r.name)

    # Launch distributed training job with 1 nodes and 1 CPU per node (adjust as needed)
    # The point of this approach is that Kubeflow believes it is running training with it's own Trainer Runtime logic in Kubernetes,
    # but actually the pod started here is just proxy which uses FirecREST to send job into LUMI

    job_id = client.train(
        runtime=client.get_runtime("remote"),
        trainer=CustomTrainer(
            func = lambda *args, **kwargs: None,  # The actual training logic is in the SLURM script and training script that are passed as parameters, so this function can be a no-op
            #func=train, # If you want to use the dummy train function defined above, you can uncomment this line and comment the previous one. In that case, you can drop the training script from LUMI-O and just have the training logic in this train() function, but for this example we want to demonstrate how to run existing training scripts in LUMI using Custom Remote Trainer, so we keep the training logic in the SLURM script and training script on LUMI-O and use a no-op function here.
            num_nodes=1,
            resources_per_node={"cpu": 0.5,
                                "memory": "1Gi"}
        ),
        options=[
            Annotations({
                "remote.trainer.kubeflow.org/slurm-uri": slurm_script,
                "remote.trainer.kubeflow.org/script-uri": training_script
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
    mlflow_tracking_uri: str,
    mlflow_experiment_name: str,
    mlflow_bucket: str,          # pass "mlflow-lumi-k" here
    isvc_name: str,
    namespace: str,
    kserve_sa: str,
    claim_name: str
):
    import mlflow
    import os
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment(mlflow_experiment_name)

    # Let's just check if there are env vars to authenticate tracking server
    mlflow_user = os.environ["MLFLOW_TRACKING_USERNAME"]   # raises KeyError if missing
    mlflow_pass = os.environ["MLFLOW_TRACKING_PASSWORD"]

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

    artifact_uri = run.info.artifact_uri  # mlflow-artifacts:/7/5e21.../artifacts
    print(f"Artifact URI: {artifact_uri}")
    
    # Strip the mlflow-artifacts: scheme and construct real S3 URI
    artifact_path = artifact_uri.replace("mlflow-artifacts:", "").lstrip("/")
    model_uri = f"s3://{mlflow_bucket}/{artifact_path}/model"
    print(f"Model URI: {model_uri}")

    from kubernetes import client as k8s_client, config
    import json

    config.load_incluster_config()  # inside KFP pod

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
                    "volumes": [
                        {
                            "name": "mount-cache",
                            "persistentVolumeClaim": {
                                "claimName": claim_name
                            }
                        }
                    ]
                }
            }
        },
    }

    group, version, plural = "serving.kserve.io", "v1beta1", "inferenceservices"

    try:
        # Try update first (patch existing)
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
        # To be continued: wait for the InferenceService to be ready here and as next step, run a test prediction against it to verify the deployment. This is left out for now for simplicity, but would be important in real production pipeline.

@pipeline(
    name="era5-example-pipeline",
    description="Fetch ERA5 data, process, push to LUMI-O, pull for training, and train a model while tracking to MLflow."
)
def era5_pipeline(
    data_url: str = "https://462001101.lumidata.eu/era5-public/era5_2025_raw.csv",
    namespace: str = "<your Kubeflow namespace>",
    data_bucket: str = "data-files",
    data_file: str = "data.csv",
    slurm_script: str = "<your S3 URI for the SLURM script>", #"s3://training-files/slurm_script_step1_unsupervised.sh",
    training_script: str = "<your S3 URI for the training script>", # Example: "s3://training-files/detect-heatwaves-training.py"
    slurm_script_supervised: str = "<your S3 URI for the supervised SLURM script>", #"s3://training-files/slurm_script_step2_supervised.sh",
    training_script_supervised: str = "<your S3 URI for the supervised training script>", # Example: "s3://training-files/supervised-heatwave-detector.py"
    mlflow_tracking_uri: str = "<your-mlflow-tracking-server-uri>",
    mlflow_experiment_name: str = "<your-mlflow-experiment-name>",
    mlflow_bucket: str = "<your-mlflow-bucket>"
):
    pvc_name = "era5-data-pvc"
    raw_data_path = "/data/era5.csv"
    processed_data_path = "/data/processed.csv"
    isvc_name = "model"
    claim_name = "kserve-mount-cache"
    kserve_sa = "kserve-sa"

    pvc_task = ensure_pvc(
        pvc_name=pvc_name,
        access_modes=["ReadWriteOnce"],
        size="10Gi",
        storage_class_name="standard-csi",
        namespace=namespace,
    )
    pvc_task.set_caching_options(False)

    fetch_task = fetch_era5_data(data_url=data_url, out_path=raw_data_path)
    fetch_task.set_caching_options(False)
    fetch_task.set_memory_request("10Gi")
    fetch_task.set_memory_limit("15Gi")
    fetch_task.set_cpu_request("1")
    fetch_task.set_cpu_limit("2")
    mount_pvc(fetch_task, pvc_name=pvc_task.outputs["pvc_name"], mount_path="/data")

    process_task = process_data(in_path=raw_data_path, out_path=processed_data_path).after(fetch_task)
    process_task.set_caching_options(False)
    process_task.set_memory_request("15Gi")
    process_task.set_memory_limit("20Gi")
    process_task.set_cpu_request("1")
    process_task.set_cpu_limit("2")
    mount_pvc(process_task, pvc_name=pvc_task.outputs["pvc_name"], mount_path="/data")

    push_clean_task = push_to_lumi_o(bucket=data_bucket, key=data_file, in_path=processed_data_path).after(process_task)
    kubernetes.use_secret_as_env(
        push_clean_task,
        secret_name="aws-secret",
        secret_key_to_env={"S3_ENDPOINT_URL": "endpoint", 
                           "AWS_ACCESS_KEY_ID": "aws_access_key_id", 
                           "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key"}
    )
    push_clean_task.set_caching_options(False)
    push_clean_task.set_memory_request("10Gi")
    push_clean_task.set_memory_limit("15Gi")
    push_clean_task.set_cpu_request("1")
    push_clean_task.set_cpu_limit("2")
    mount_pvc(push_clean_task, pvc_name=pvc_task.outputs["pvc_name"], mount_path="/data")

    with If(pvc_task.outputs["created"] == "true"):
        delete_task = DeletePVC(pvc_name=pvc_task.outputs["pvc_name"])
        delete_task.after(push_clean_task)

    train_task = train_model(
        slurm_script=slurm_script,
        training_script=training_script
    ).after(push_clean_task)
    train_task.set_caching_options(False)

    ### Below we move into next step of the process. We use the labelled dataset created in the previous steps to train a supervised model which should improve the performance of the model.
    ### It is trained in LUMI supercomputer using Kubeflow Custom Remote Trainer like we did before. We are reusing the functions defined for the previous stage but use different parameters.

    supervised_train_task = train_model(
        slurm_script=slurm_script_supervised,
        training_script=training_script_supervised
    ).after(train_task)
    supervised_train_task.set_caching_options(False)

    ### Below is the third step: deploy supervised model into KServe. 
    ### The deployment component fetches the latest run from MLflow Tracking Server, extracts the S3 URI for the tracked model, and creates or updates a KServe InferenceService with that model.

    deploy_task = deploy_to_kserve(
        mlflow_tracking_uri=mlflow_tracking_uri,
        mlflow_experiment_name=mlflow_experiment_name,
        mlflow_bucket=mlflow_bucket,
        isvc_name=isvc_name,
        namespace=namespace,
        kserve_sa=kserve_sa,
        claim_name=claim_name
    ).after(supervised_train_task)
    kubernetes.use_secret_as_env(
        deploy_task,
        secret_name="mlflow-secret",
        secret_key_to_env={"MLFLOW_TRACKING_USERNAME": "MLFLOW_TRACKING_USERNAME", 
                           "MLFLOW_TRACKING_PASSWORD": "MLFLOW_TRACKING_PASSWORD"}
    )
    deploy_task.set_caching_options(False)

if __name__ == "__main__":
    # Compile the pipeline into a YAML file
    compiler.Compiler().compile(era5_pipeline, '303_ERA5-full-example-pipeline.yaml')