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
    packages_to_install=["boto3<1.36.0"]
)
def pull_from_lumi_o(
    file: str,
    bucket: str,
    output_data: Output[Dataset]
    ):

    import boto3
    from botocore.client import Config
    import os

    print("Collecting " + file + " from the bucket: " + bucket)
    endpoint = os.environ.get("endpoint")
    aws_access_key_id = os.environ.get("aws_access_key_id")
    aws_secret_access_key = os.environ.get("aws_secret_access_key")

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        config=Config(signature_version="s3v4"),
    )
    s3.download_file(bucket, file, output_data.path)


@component(
    base_image="python:3.9",
    packages_to_install=["pyfirecrest", "boto3<1.36.0"]
)
def push_files_to_lumi(
    input_training_script: Input[Dataset],
    file_name: str,
    remote_path: str
    ):

    import firecrest as fc
    import os, logging

    # Set up env vars
    token = os.environ.get("token")
    firecrest_url = os.environ.get("firecrest_url")
    machine = os.environ.get("machine")
    account = os.environ.get("account")

    # Set up logging
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s:%(name)s:%(message)s",
    )
    logging.getLogger("firecrest").setLevel(logging.INFO)

    # Authentication
    class StaticTokenAuth:
        def __init__(self, token: str):
            self._token = token

        def get_access_token(self) -> str:
            # Could also refresh from env/file here, but we did it already above
            return self._token

    auth = StaticTokenAuth(token)
    client = fc.v2.Firecrest(
        firecrest_url=firecrest_url,
        authorization=auth,
        verify=True,
    )
    

    # Get the actual path string from the Dataset artifact
    input_training_script = input_training_script.path + "/" + file_name
    files_to_upload = [input_training_script]

    # To upload file
    for file_path in files_to_upload:
        filename = os.path.basename(file_path)
        directory_path = os.path.dirname(file_path)
        print(f"File_path: {file_path}")
        print(f"Filename: {filename}")
        print(f"Directoryname: {directory_path}")
        print(f"Remote path: {remote_path}")

        print(f"Uploadataan: {filename}") 
        
        try:
            client.upload(
                system_name=machine,
                local_file=directory_path,
                directory=remote_path,
                filename=filename,
                account=account,
                blocking=True
            )
            print(f"✓ Uploaded {filename} to {remote_path} on {machine}")
        except fc.FirecrestException as e:
            print(f"✗ FirecREST failed {filename}: {e}")
            print(f"Responses: {[r.status_code for r in e.responses]}")
        except FileNotFoundError:
            print(f"✗ Local file missing: {filename}")
        except Exception as e:
            print(f"✗ Unexpected: {filename} -> {e}")

    # we need to give execution permissions to it after upload, otherwise SLURM will not execute it
    full_remote_file_path = f"{remote_path}{filename}"
    client.chmod(
        system_name=machine,
        path=full_remote_file_path,
        mode="760"
    )
    
    files = client.list_files(machine, remote_path)
    print(files)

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
def train_model(slurm_script: str):

    from kubeflow.trainer import TrainerClient, CustomTrainer
    from kubeflow.trainer.options import Annotations

    # Dummy train-function to please Kubeflow CustomTrainer logic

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
            func=train,
            num_nodes=1,
            resources_per_node={"cpu": 1,
                                "memory": "1Gi"}
        ),
        options=[
            Annotations({
                "remote.trainer.kubeflow.org/slurm-uri": slurm_script
            })
        ],
    )
    client.wait_for_job_status(job_id, status={"Complete"}, timeout=7200)
    print(f"Rainerin training job finished: {job_id}")

@pipeline(
    name="era5-example-pipeline",
    description="Fetch ERA5 data, process, push to LUMI-O, pull for training, and train a model while tracking to MLflow."
)
def era5_pipeline(
    data_url: str = "https://462001101.lumidata.eu/era5-public/era5_2025_raw.csv",
    namespace: str = "<<YOUR KUBEFLOW NAMESPACE>>",
    data_bucket: str = "data-files",
    training_files_bucket: str = "training-files",
    data_file: str = "data.csv",
    slurm_script: str = "s3://training-files/slurm_script.sh",
    training_script: str = "detect-heatwaves-training.py",
    lumi_training_script_path: str = "/scratch/project_XXXXXX/pipeline_files/",
    slurm_script_supervised: str = "s3://training-files/slurm_script_supervised.sh",
    training_script_supervised: str = "supervised-heatwave-detector.py",
):
    pvc_name = "era5-data-pvc"
    raw_data_path = "/data/era5.csv"
    processed_data_path = "/data/processed.csv"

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

    pull_training_script_task = pull_from_lumi_o(file=training_script, bucket=training_files_bucket).after(process_task)
    kubernetes.use_secret_as_env(
        pull_training_script_task,
        secret_name="aws-secret",
        secret_key_to_env={"S3_ENDPOINT_URL": "endpoint", 
                           "AWS_ACCESS_KEY_ID": "aws_access_key_id", 
                           "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key"}
    )
    pull_training_script_task.set_caching_options(True)

    push_files_to_lumi_task = push_files_to_lumi(
        input_training_script=pull_training_script_task.outputs["output_data"],
        file_name=training_script,
        remote_path=lumi_training_script_path
        ).after(pull_training_script_task, process_task)
    kubernetes.use_secret_as_env(
        push_files_to_lumi_task,
        secret_name="firecrest-secret",
        secret_key_to_env={"FIRECREST_TOKEN": "token",
                           "FIRECREST_URL": "firecrest_url",
                           "FIRECREST_MACHINE": "machine",
                           "FIRECREST_ACCOUNT": "account"}
    )
    push_files_to_lumi_task.set_caching_options(False)

    train_task = train_model(
        slurm_script=slurm_script
    ).after(push_files_to_lumi_task)
    train_task.set_caching_options(False)

    ### Below we move into next step of the process. We use the labelled dataset created in the previous steps to train a supervised model which should improve the performance of the model.
    ### It is trained in LUMI supercomputer using Kubeflow Custom Remote Trainer like we did before. We are reusing the functions defined for the previous stage but use different parameters.

    pull_training_script_task = pull_from_lumi_o(
        file=training_script_supervised, 
        bucket=training_files_bucket).after(train_task)
    kubernetes.use_secret_as_env(
        pull_training_script_task,
        secret_name="aws-secret",
        secret_key_to_env={"S3_ENDPOINT_URL": "endpoint", 
                           "AWS_ACCESS_KEY_ID": "aws_access_key_id", 
                           "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key"}
    )
    pull_training_script_task.set_caching_options(True)

    push_files_to_lumi_task = push_files_to_lumi(
        input_training_script=pull_training_script_task.outputs["output_data"],
        file_name=training_script_supervised,
        remote_path=lumi_training_script_path
        ).after(pull_training_script_task)
    kubernetes.use_secret_as_env(
        push_files_to_lumi_task,
        secret_name="firecrest-secret",
        secret_key_to_env={"FIRECREST_TOKEN": "token",
                           "FIRECREST_URL": "firecrest_url",
                           "FIRECREST_MACHINE": "machine",
                           "FIRECREST_ACCOUNT": "account"}
    )
    push_files_to_lumi_task.set_caching_options(False)

    train_task = train_model(
        slurm_script=slurm_script_supervised
    ).after(push_files_to_lumi_task)
    train_task.set_caching_options(False)

if __name__ == "__main__":
    # Compile the pipeline into a YAML file
    compiler.Compiler().compile(era5_pipeline, '303_ERA5-full-example-pipeline.yaml')