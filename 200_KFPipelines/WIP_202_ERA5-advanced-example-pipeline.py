#!/bin/bash
# This is an example Kubeflow pipeline that demonstrates how to fetch ERA5 data, process it, push it to LUMI-O, push training script into LUMI supercomputer, and train a model with LUMI while tracking to external MLflow Tracking Server.
# NOTE! This pipeline expects you have run Notebook examples from `100_Notebook_ERA5_example` to create and push the necessary SLURM script and training script to LUMI-O, and that you have the necessary secrets set up for CDSAPI, LUMI-O, Firecrest and MLflow created by instructions in the README.md of `200_Advanced_ERA5_example` directory.
# NOTE! First step before running: alter the filenames in the pipeline-section at the bottom of the file to match the actual files you have in your LUMI-O bucket. The example assumes you have `slurm_script.sh` and `detect-heatwaves-training.py` in your bucket, but if you have different names, change those here.

# To run this pipeline, save it as 302_ERA5-advanced-example-pipeline.py, compile it to a YAML file, and then upload it to your Kubeflow Pipelines UI.
# Example usage:
# 1. Save this code to 302_ERA5-advanced-example-pipeline.py
# 2. Compile the pipeline by running: python 302_ERA5-advanced-example-pipeline.py
# 3. Upload 302_ERA5-advanced-example-pipeline.yaml to Kubeflow Pipelines and run it

# This example collects only a small subset of ERA5 data (first 15 days of July-October 2025) to keep the runtime short for demonstration purposes. You can modify the `fetch_era5_data` component to collect more data as needed.
# This example uses plain firecrest to run the training job on LUMI instead of Custom remote Trainer.


from kfp import kubernetes, compiler
from kfp.dsl import Input, Output, Dataset, Model, component, pipeline
from typing import NamedTuple

@component(
    base_image="python:3.9",
    packages_to_install=["cdsapi", "xarray", "netCDF4"]
)
def fetch_era5_data(output_data: Output[Dataset]):
    import os
    import cdsapi

    url = os.environ.get("CDSAPI_URL")
    key = os.environ.get("CDSAPI_KEY")

    # Fails fast if env vars are missing
    if not url or not key:
        raise RuntimeError("CDSAPI_URL or CDSAPI_KEY not set in environment")

    c = cdsapi.Client(url=url, key=key)
    dataset = 'reanalysis-era5-single-levels'
    request = {
        'product_type': 'reanalysis',
        'format': 'netcdf',
        'variable': [
            '2m_temperature',
            '2m_dewpoint_temperature',
            '10m_u_component_of_wind',
            '10m_v_component_of_wind',
        ],
        'year': '2025',
        'month': ['07', '08', '09', '10'],
        'day': [f'{i:02d}' for i in range(1, 16)],
        'time': [f'{i:02d}:00' for i in range(24)],
        'area': [70, -10, 59, 32],
    }
    c.retrieve(dataset, request, output_data.path)

@component(
    base_image="python:3.9",
    packages_to_install=["pandas", "xarray", "numpy", "netCDF4"]
)
def process_data(input_data: Input[Dataset], output_data: Output[Dataset]):
    import xarray as xr
    import pandas as pd
    import numpy as np

    data = xr.open_dataset(input_data.path)
    T_kelvin = data['t2m']
    T_celsius = T_kelvin - 273.15
    data['temperature_celcius'] = T_celsius

    Td_kelvin = data['d2m']
    Td_celsius = Td_kelvin - 273.15

    def saturation_vapor_pressure(T):
        return 6.112 * np.exp((17.62 * T) / (243.12 + T))

    es_T = saturation_vapor_pressure(T_celsius)
    es_Td = saturation_vapor_pressure(Td_celsius)
    RH = 100 * (es_Td / es_T)
    data['relative_humidity'] = RH

    u = data['u10']
    v = data['v10']
    wind_speed = np.sqrt(u**2 + v**2)
    data['wind_speed'] = wind_speed

    daily_max_temp = data['temperature_celcius'].resample(valid_time='1D').max()
    daily_max_humidity = data['relative_humidity'].resample(valid_time='1D').max()
    daily_max_wind = data['wind_speed'].resample(valid_time='1D').max()

    df_temp = daily_max_temp.to_dataframe(name='max_temp')
    df_humidity = daily_max_humidity.to_dataframe(name='max_humidity')
    df_wind = daily_max_wind.to_dataframe(name='max_wind_speed')

    df_daily = pd.concat([df_temp, df_humidity, df_wind], axis=1).dropna().reset_index()

    if not df_daily.empty:
        df_daily.to_csv(output_data.path, index=False)
        print(f"Saving processed data to: {output_data.path}")
    else:
        raise ValueError("Processed DataFrame is empty.")


@component(
    base_image="python:3.9",
    packages_to_install=["boto3<1.36.0"]
)
def push_to_lumi_o(input_data: Input[Dataset], bucket: str, key: str):
    
    import boto3
    from botocore.client import Config
    import os

    # Set up env vars
    endpoint = os.environ.get("endpoint")
    aws_access_key_id = os.environ.get("aws_access_key_id")
    aws_secret_access_key = os.environ.get("aws_secret_access_key")

    # Ensure the file exists and is not empty
    if not os.path.exists(input_data.path):
        raise FileNotFoundError(f"File not found: {input_data.path}")
    if os.path.getsize(input_data.path) == 0:
        raise ValueError(f"File is empty: {input_data.path}")

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        config=Config(signature_version="s3v4"),
    )
    s3.upload_file(input_data.path, bucket, key)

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
    packages_to_install=["pyfirecrest", "boto3<1.36.0"]
)
def train_model(
    input_slurm_script: Input[Dataset],
    remote_path: str, 
    model_output: Output[Model]):

    import firecrest as fc
    import os, logging
    import time
    from datetime import datetime

    # Set up env vars
    token = os.environ.get("token")
    firecrest_url = os.environ.get("firecrest_url")
    machine = os.environ.get("machine")
    remote_root = remote_path

    run_time = datetime.fromtimestamp(time.time()).strftime("%Y-%m-%d/%H_%M_%S")
    full_remote_path = f"{remote_root}/Juha_{run_time}"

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

    try:
        job = client.submit(machine, working_dir=full_remote_path, script_local_path=input_slurm_script.path)
        print(f"Job submitted: {job}")
        
    except fc.FirecrestException as e:
        print(f"Submit failed: {e}")
        
        # Key debug info from SLURM/FirecREST
        for i, resp in enumerate(e.responses):
            print(f"Response {i}: Status={resp.status_code}")
            print(f"Body: {resp.body}")
            print(f"Message: {resp.json().get('message', 'N/A') if resp.body else 'No body'}")
            print("---")
        
        # Quick SLURM error check
        slurm_errors = ["Invalid partition", "Invalid account", "ReqNodeNotAvail"]
        for resp in e.responses:
            if any(err in resp.body for err in slurm_errors):
                print("SLURM config issue - check partition/account/nodes")

@pipeline(
    name="era5-pipeline-firecrest",
    description="Fetch ERA5 data, process, push to LUMI-O, pull for training, and train a model while tracking to MLflow."
)
def era5_pipeline():
    data_bucket = "data-files"
    training_files_bucket = "training-files"
    data_file = "data.csv"
    slurm_script = "slurm_script.sh"
    training_script = "detect-heatwaves-training.py"
    lumi_training_script_path = "/scratch/project_XXXXXXX/pipeline_files/"
    lumi_run_path = "/scratch/project_XXXXXXX/pipeline_runs/"


    fetch_task = fetch_era5_data(
    )
    kubernetes.use_secret_as_env(
        fetch_task,
        secret_name="cdsapi-secret",
        secret_key_to_env={
            "url": "CDSAPI_URL",
            "key": "CDSAPI_KEY",
        },
    )
    fetch_task.set_caching_options(True)

    process_task = process_data(input_data=fetch_task.outputs["output_data"])
    process_task.set_caching_options(False)
    process_task.set_caching_options(False)
    process_task.set_memory_request("2Gi")
    process_task.set_memory_limit("4Gi")
    process_task.set_cpu_request("0.5")
    process_task.set_cpu_limit("1")

    push_clean_task = push_to_lumi_o(input_data=process_task.outputs["output_data"], bucket=data_bucket, key=data_file).after(process_task)
    kubernetes.use_secret_as_env(
        push_clean_task,
        secret_name="aws-secret",
        secret_key_to_env={"S3_ENDPOINT_URL": "endpoint", 
                           "AWS_ACCESS_KEY_ID": "aws_access_key_id", 
                           "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key"}
    )
    push_clean_task.set_caching_options(True)
    push_clean_task.set_memory_request("2Gi")
    push_clean_task.set_memory_limit("4Gi")
    push_clean_task.set_cpu_request("0.5")
    push_clean_task.set_cpu_limit("1")

    pull_slurm_script_task = pull_from_lumi_o(file=slurm_script, bucket=training_files_bucket).after(process_task)
    kubernetes.use_secret_as_env(
        pull_slurm_script_task,
        secret_name="aws-secret",
        secret_key_to_env={"S3_ENDPOINT_URL": "endpoint", 
                           "AWS_ACCESS_KEY_ID": "aws_access_key_id", 
                           "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key"}
    )
    pull_slurm_script_task.set_caching_options(False)

    pull_training_script_task = pull_from_lumi_o(file=training_script, bucket=training_files_bucket).after(process_task)
    kubernetes.use_secret_as_env(
        pull_training_script_task,
        secret_name="aws-secret",
        secret_key_to_env={"S3_ENDPOINT_URL": "endpoint", 
                           "AWS_ACCESS_KEY_ID": "aws_access_key_id", 
                           "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key"}
    )
    pull_training_script_task.set_caching_options(False)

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
        input_slurm_script=pull_slurm_script_task.outputs["output_data"],
        remote_path=lumi_run_path
        ).after(pull_slurm_script_task, push_files_to_lumi_task)
    kubernetes.use_secret_as_env(
        train_task,
        secret_name="firecrest-secret",
        secret_key_to_env={"FIRECREST_TOKEN": "token",
                           "FIRECREST_URL": "firecrest_url",
                           "FIRECREST_MACHINE": "machine",
                           "FIRECREST_ACCOUNT": "account"}
    )
    train_task.set_caching_options(False)

if __name__ == "__main__":
    # Compile the pipeline into a YAML file
    compiler.Compiler().compile(era5_pipeline, '302_ERA5-advanced-example-pipeline.yaml')