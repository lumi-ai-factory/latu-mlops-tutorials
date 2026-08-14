#!/bin/bash
# This is an example Kubeflow pipeline that demonstrates how to use DVC to version control the processed dataset and push it to LUMI-O, and then pull it back for further usage.
# NOTE! This pipeline expects you have Github repository and the necessary secrets set up for LUMI-O and Github created by instructions in the README.md of `200_Advanced_ERA5_example` directory. Github-secret yaml file is located in the 500-directory.
# NOTE! First step before running: alter the filenames in the pipeline-section at the bottom of the file to match the actual files you have in your LUMI-O bucket.

# To run this pipeline, save it as 502_ERA5-dataset-vc-example-pipeline.py, compile it to a YAML file, and then upload it to your Kubeflow Pipelines UI.
# Example usage:
# 1. Save this code to 502_ERA5-dataset-vc-example-pipeline.py
# 2. Compile the pipeline by running: python 502_ERA5-dataset-vc-example-pipeline.py
# 3. Upload 502_ERA5-dataset-vc-example-pipeline.yaml to Kubeflow Pipelines and run it

# This example collects only a small subset of ERA5 data (January 2025) to keep the runtime short for demonstration purposes. 
# This example uses DVC to version control the processed dataset and push it to LUMI-O, and then pull it back for further usage.


import datetime

from kfp import kubernetes, compiler
from kfp import dsl
from kfp.dsl import Input, Output, Dataset, component, pipeline

@dsl.component(
    base_image="python:3.9",
    packages_to_install=["requests"]
)
def fetch_era5_data(data_url: str, output_data: Output[Dataset]):
    import requests

    response = requests.get(data_url)
    response.raise_for_status()
    with open(output_data.path, 'wb') as f:
        f.write(response.content)

@dsl.component(
    base_image="python:3.9",
    packages_to_install=["pandas", "numpy"]
)
def process_data(input_data: Input[Dataset], output_data: Output[Dataset]):
    import pandas as pd
    import numpy as np

    df = pd.read_csv(input_data.path)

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
        df_daily.to_csv(output_data.path, index=False)
        print(f"Saving processed data to: {output_data.path}")
    else:
        raise ValueError("Processed DataFrame is empty.")

@dsl.component(
    base_image="registry.apps.v1.lumi-k.eu/laif-mlops-images/dvc-baseimage:latest"
)
def version_and_push_dataset(
    input_data: Input[Dataset],
    dvc_remote_url: str,
    dvc_remote_name: str,
    git_remote_url: str,
    git_branch: str,
    data_file: str = "data.csv",   # <-- new: stable, explicit filename
):
    import os
    import shutil
    import subprocess
    import tempfile

    if not os.path.exists(input_data.path):
        raise FileNotFoundError(f"File not found: {input_data.path}")
    if os.path.getsize(input_data.path) == 0:
        raise ValueError(f"File is empty: {input_data.path}")

    env = os.environ.copy()
    env["AWS_ACCESS_KEY_ID"] = os.environ["aws_access_key_id"]
    env["AWS_SECRET_ACCESS_KEY"] = os.environ["aws_secret_access_key"]
    env["AWS_EC2_METADATA_DISABLED"] = "true"
    if os.environ.get("AWS_DEFAULT_REGION"):
        env["AWS_DEFAULT_REGION"] = os.environ["AWS_DEFAULT_REGION"]
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)

    git_token = os.environ["git_token"].strip()
    git_user = os.environ["git_username"].strip()
    git_email = os.environ["git_email"].strip()

    auth_remote_url = f"https://{git_user}:{git_token}@{git_remote_url.replace('https://', '')}"
    auth_remote_url = auth_remote_url.strip()

    parent = tempfile.mkdtemp(prefix="dvc-step-")
    workdir = os.path.join(parent, "repo")

    print("workdir:", workdir)

    clone_result = subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", git_branch, auth_remote_url, workdir],
        env=env,
    )
    if clone_result.returncode == 0:
        print("Cloned existing repo")
    else:
        print("Clone failed (likely empty repo/branch) — initializing fresh repo")
        os.makedirs(workdir, exist_ok=True)
        subprocess.run(["git", "init"], cwd=workdir, check=True, env=env)
        subprocess.run(["git", "branch", "-M", git_branch], cwd=workdir, check=True, env=env)
        subprocess.run(["git", "remote", "add", "origin", auth_remote_url], cwd=workdir, check=True, env=env)

    subprocess.run(["git", "config", "user.email", git_email], cwd=workdir, check=True, env=env)
    subprocess.run(["git", "config", "user.name", git_user], cwd=workdir, check=True, env=env)

    # --- copy the new dataset in under the STABLE filename, not input_data's own basename ---
    data_dir = os.path.join(workdir, "data")
    os.makedirs(data_dir, exist_ok=True)
    target_file = os.path.join(data_dir, data_file)
    shutil.copy2(input_data.path, target_file)

    if not os.path.exists(os.path.join(workdir, ".dvc")):
        subprocess.run(["dvc", "init"], cwd=workdir, check=True, env=env)
        subprocess.run(["dvc", "remote", "add", "-d", dvc_remote_name, dvc_remote_url], cwd=workdir, check=True, env=env)

    endpoint = os.environ.get("endpoint")
    if endpoint:
        subprocess.run(
            ["dvc", "remote", "modify", dvc_remote_name, "endpointurl", endpoint],
            cwd=workdir, check=True, env=env,
        )

    subprocess.run(["dvc", "add", target_file], cwd=workdir, check=True, env=env)
    subprocess.run(["dvc", "push"], cwd=workdir, env=env, check=True)

    subprocess.run(["git", "add", "-A"], cwd=workdir, check=True, env=env)
    subprocess.run(["git", "status", "--short"], cwd=workdir, check=True, env=env)

    commit = subprocess.run(
        ["git", "commit", "-m", f"Update dataset: {data_file}"],
        cwd=workdir, env=env,
    )
    if commit.returncode != 0:
        print("Nothing to commit (dataset unchanged) — skipping push.")
        return

    for attempt in range(3):
        push = subprocess.run(["git", "push", "-u", "origin", git_branch], cwd=workdir, env=env)
        if push.returncode == 0:
            break
        print(f"Push attempt {attempt + 1} rejected, fetching + rebasing")
        subprocess.run(["git", "fetch", "origin", git_branch], cwd=workdir, check=True, env=env)
        subprocess.run(["git", "rebase", f"origin/{git_branch}"], cwd=workdir, check=True, env=env)
    else:
        raise RuntimeError("Failed to push after retries")

    print(f"Versioned file: {target_file}")
    print(f"DVC remote: {dvc_remote_url}")
    print(f"Git metadata pushed to branch: {git_branch}")

@dsl.component(
    base_image="registry.apps.v1.lumi-k.eu/laif-mlops-images/dvc-baseimage:latest"
)
def fetch_dataset_from_git(
    git_remote_url: str,
    git_branch: str,
    dataset_output: Output[Dataset],
    data_file: str = "data.csv",   # <-- same param name/value as the push component
):
    import os
    import subprocess
    import shutil
    import tempfile

    dvc_path = os.path.join("data", data_file)  # built the same way on both sides

    workdir = tempfile.mkdtemp(prefix="dvc-git-")
    repo_dir = os.path.join(workdir, "repo")

    env = os.environ.copy()
    env["AWS_ACCESS_KEY_ID"] = os.environ["aws_access_key_id"]
    env["AWS_SECRET_ACCESS_KEY"] = os.environ["aws_secret_access_key"]
    env["AWS_EC2_METADATA_DISABLED"] = "true"
    if os.environ.get("AWS_DEFAULT_REGION"):
        env["AWS_DEFAULT_REGION"] = os.environ["AWS_DEFAULT_REGION"]
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)

    git_token = os.environ["git_token"].strip()
    git_user = os.environ["git_username"].strip()

    auth_remote_url = f"https://{git_user}:{git_token}@{git_remote_url.replace('https://', '')}"
    auth_remote_url = auth_remote_url.strip()

    print("repo_dir:", repo_dir)
    print("dvc_path:", dvc_path)

    clone_args = ["git", "clone", "--depth", "1"]
    if git_branch:
        clone_args.extend(["--branch", git_branch])
    clone_args.extend([auth_remote_url, repo_dir])

    try:
        subprocess.run(clone_args, check=True, env=env)
    except subprocess.CalledProcessError:
        print(f"Shallow clone with --branch {git_branch} failed, retrying as full clone + checkout")
        shutil.rmtree(repo_dir, ignore_errors=True)
        subprocess.run(["git", "clone", auth_remote_url, repo_dir], check=True, env=env)
        subprocess.run(["git", "checkout", git_branch], cwd=repo_dir, check=True, env=env)

    subprocess.run(["dvc", "version"], cwd=repo_dir, check=True, env=env)

    endpoint = os.environ.get("endpoint")
    if endpoint:
        # dvc_remote_name isn't known here unless committed in .dvc/config already,
        # which it will be since the push component commits it.
        pass  # no override needed if .dvc/config already has the right endpoint

    subprocess.run(["dvc", "pull", dvc_path], cwd=repo_dir, check=True, env=env)

    data_file_path = os.path.join(repo_dir, dvc_path)
    if not os.path.exists(data_file_path):
        raise FileNotFoundError(f"DVC pull did not produce expected file: {data_file_path}")

    os.makedirs(os.path.dirname(dataset_output.path), exist_ok=True)
    shutil.copy2(data_file_path, dataset_output.path)

    print(f"Pulled dataset from {git_remote_url}@{git_branch} -> {dataset_output.path}")

@dsl.pipeline(
    name="era5-pipeline-data-version-control",
    description="Fetch ERA5 data, process, use DVC to version control the processed dataset and push it to LUMI-O, and then pull it back for further usage."
)
def era5_pipeline(
    data_url: str = "https://462001101.lumidata.eu/era5-public/era5_2025_m1_raw.csv",
    data_file: str = "data.csv",
    dvc_remote_url: str ="s3://data-files/data-dvc-cache",
    dvc_remote_name: str="data/v1",
    git_remote_url: str = "https://github.com/<your-username>/<your-repo>.git",
    git_branch: str = "main",
):
    fetch_task = fetch_era5_data(data_url=data_url)
    fetch_task.set_caching_options(False)
    fetch_task.set_memory_request("10Gi")
    fetch_task.set_memory_limit("15Gi")
    fetch_task.set_cpu_request("1")
    fetch_task.set_cpu_limit("2")

    process_task = process_data(
        input_data=fetch_task.outputs["output_data"])
    process_task.set_caching_options(False  )
    process_task.set_memory_request("10Gi")
    process_task.set_memory_limit("15Gi")
    process_task.set_cpu_request("1")
    process_task.set_cpu_limit("2")

    vc_clean_task = version_and_push_dataset(
        input_data=process_task.outputs["output_data"],
        dvc_remote_url=dvc_remote_url,
        dvc_remote_name=dvc_remote_name,
        git_remote_url=git_remote_url,
        git_branch=git_branch
    )
    kubernetes.use_secret_as_env(
        vc_clean_task,
        secret_name="git-secret",
        secret_key_to_env={"GIT_USERNAME": "git_username", 
                           "GIT_TOKEN": "git_token",
                           "GIT_EMAIL": "git_email"}
    )
    kubernetes.use_secret_as_env(
        vc_clean_task,
        secret_name="aws-secret",
        secret_key_to_env={"S3_ENDPOINT_URL": "endpoint", 
                           "AWS_ACCESS_KEY_ID": "aws_access_key_id", 
                           "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key"}
    )
    vc_clean_task.set_caching_options(False)
    vc_clean_task.set_memory_request("2Gi")
    vc_clean_task.set_memory_limit("4Gi")
    vc_clean_task.set_cpu_request("0.5")
    vc_clean_task.set_cpu_limit("1")
    
    fetch_dataset_task = fetch_dataset_from_git(
        git_remote_url=git_remote_url,
        git_branch=git_branch,  # or "v1.0.0" or a commit SHA
        data_file=data_file,
    ).after(vc_clean_task)
    kubernetes.use_secret_as_env(
        fetch_dataset_task,
        secret_name="git-secret",
        secret_key_to_env={"GIT_USERNAME": "git_username", 
                           "GIT_TOKEN": "git_token",
                           "GIT_EMAIL": "git_email"}
    )
    kubernetes.use_secret_as_env(
        fetch_dataset_task,
        secret_name="aws-secret",
        secret_key_to_env={"S3_ENDPOINT_URL": "endpoint", 
                           "AWS_ACCESS_KEY_ID": "aws_access_key_id", 
                           "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key"}
    )
    fetch_dataset_task.set_caching_options(False)
    fetch_dataset_task.set_memory_request("2Gi")
    fetch_dataset_task.set_memory_limit("4Gi")
    fetch_dataset_task.set_cpu_request("0.5")
    fetch_dataset_task.set_cpu_limit("1")

if __name__ == "__main__":
    # Compile the pipeline into a YAML file
    compiler.Compiler().compile(era5_pipeline, '502_ERA5-dataset-vc-example-pipeline.yaml')