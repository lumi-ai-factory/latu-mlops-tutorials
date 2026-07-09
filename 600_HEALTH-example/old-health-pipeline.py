from typing import List
from urllib.parse import urlparse

from kfp import client
from kfp import dsl
from kfp import compiler
from kfp import kubernetes
from kfp.dsl import Dataset
from kfp.dsl import Input
from kfp.dsl import Model
from kfp.dsl import Output


@dsl.component(
    base_image="python:3.12",
    packages_to_install=['pandas==2.2.3', 'fsspec', 'huggingface_hub']
)
def fetch_data(data_url: str, dataset: Output[Dataset]):
    import pandas as pd

    df = pd.read_json(data_url, lines=True)
    print(df.shape)
    print(df.info())

    #df.to_csv(dataset.path, index=False)
    df.to_json(dataset.path, index=False, orient='records', lines=True)

# 2. Processor — handles one split, returns one processed dataset
@dsl.component(
    base_image="python:3.12",
    packages_to_install=['pandas==2.2.3']
)
def process_split(
    input_data: Input[Dataset],
    parts: int,
    process_number: int,
    processed: Output[Dataset]
):
    import pandas as pd

    def split_dataframe(df: pd.DataFrame, parts: int) -> list[pd.DataFrame]:
        """Split a DataFrame into `parts` roughly equal chunks."""
        chunk_size = len(df) // parts
        remainder = len(df) % parts

        chunks = []
        start = 0
        for idx in range(parts):
            # Distribute the remainder rows across the first chunks
            extra = 1 if idx < remainder else 0
            end = start + chunk_size + extra
            chunks.append(df.iloc[start:end].reset_index(drop=True))
            start = end

        return chunks
    
    if parts < 1:
        raise ValueError(f"'parts' must be >= 1, got {parts}")
    if not (0 <= process_number < parts):
        raise ValueError(f"'process_number' must be in range [0, {parts - 1}], got {process_number}")

    with open(input_data.path) as f:
        df = pd.read_json(f, lines=True)
    
    chunks = split_dataframe(df, parts)
    chunk = chunks[process_number]

    print(chunk)
    print(f"Processing chunk {process_number + 1}/{parts} with {len(chunk)} rows")
    print(chunk.shape)

    chunk.to_json(processed.path, index=False, orient='records', lines=True)

@dsl.component(
    base_image="python:3.12",
    packages_to_install=['pandas==2.2.3']
)
def check_data(
    input_data: Input[Dataset]
):
    import pandas as pd
    with open(input_data.path) as f:
        df = pd.read_json(f, lines=True)
    print(df.shape)
    print(df.info())
    print(df)
    #df.to_json(processed.path, index=False, orient='records', lines=True)

@dsl.component(
    base_image="python:3.12",
    packages_to_install=["boto3<1.36.0", "pandas==2.2.3"]
)
def push_data(bucket_name: str, key: str, input_data: Input[Dataset]):
    
    import boto3
    from botocore.client import Config
    import os
    import pandas as pd

    with open(input_data.path) as f:
        df = pd.read_json(f, lines=True)

    #in_path = Path("/data/processed.json")
    print("bucket_name: ", bucket_name)
    print("key: ", key)

    # Set up env vars
    endpoint = os.environ.get("endpoint")
    aws_access_key_id = os.environ.get("aws_access_key_id")
    aws_secret_access_key = os.environ.get("aws_secret_access_key")

    """
    # Ensure the file exists and is not empty
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"File not found: {in_path}")
    if os.path.getsize(in_path) == 0:
        raise ValueError(f"File is empty: {in_path}")
    """
    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        config=Config(signature_version="s3v4"),
    )
    s3.create_bucket(Bucket=bucket_name)  # Create bucket if it doesn't exist
    s3.upload_file(input_data.path, bucket_name, key)

@dsl.component(
    base_image="python:3.12",
    packages_to_install=["kubeflow", "boto3<1.36.0"]
)
def train_model(slurm_script: str, training_script_prefix: str, process_number: int, bucket_prefix: str):

    from kubeflow.trainer import TrainerClient, CustomTrainer
    from kubeflow.trainer.options import Annotations

    # Dummy train-function to please Kubeflow CustomTrainer logic
    # This function will never run

    def train():
        print("")

    client = TrainerClient()
    for r in client.list_runtimes():
        print(" -", r.name)

    # Launch distributed training job with 1 nodes and 0.5 CPU per node (adjust as needed)
    # The point of this approach is that Kubeflow believes it is running training with it's own Trainer Runtime logic in Kubernetes,
    # but actually the pod started here is just proxy which uses FirecREST to send job into LUMI

    training_script = f"s3://{bucket_prefix}-{process_number}/{training_script_prefix}.py"

    job_id = client.train(
        runtime=client.get_runtime("remote"),
        trainer=CustomTrainer(
            func=train,
            num_nodes=1,
            resources_per_node={"cpu": "0.5",
                                "memory": "1Gi"}
        ),
        options=[
            Annotations({
                "remote.trainer.kubeflow.org/slurm-uri": slurm_script,
                "remote.trainer.kubeflow.org/script-uri": training_script
            })
        ],
    )
    client.wait_for_job_status(job_id, status={"Complete"}, timeout=36000)
    print(f"Rainerin training job finished: {job_id}")

@dsl.component(
    base_image="python:3.12",
    packages_to_install=["boto3<1.36.0", "pandas==2.2.3"]
)
def pull_data(
    bucket_name: str,
    key: str,
    output_data: Output[Dataset]
    ):

    import boto3
    from botocore.client import Config
    import os

    print("Collecting " + key + " from the bucket: " + bucket_name)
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
    s3.download_file(bucket_name, key, output_data.path)

@dsl.component(
    base_image="python:3.12",
    packages_to_install=["kubeflow", "boto3<1.36.0"]
)
def finetune_model(slurm_script: str, training_script: str):

    from kubeflow.trainer import TrainerClient, CustomTrainer
    from kubeflow.trainer.options import Annotations

    # Dummy train-function to please Kubeflow CustomTrainer logic
    # This function will never run

    def train():
        print("")

    client = TrainerClient()
    for r in client.list_runtimes():
        print(" -", r.name)

    # Launch distributed training job with 1 nodes and 0.5 CPU per node (adjust as needed)
    # The point of this approach is that Kubeflow believes it is running training with it's own Trainer Runtime logic in Kubernetes,
    # but actually the pod started here is just proxy which uses FirecREST to send job into LUMI

    #training_script = f"s3://{bucket_prefix}-{process_number}/{training_script_prefix}.py"

    job_id = client.train(
        runtime=client.get_runtime("remote"),
        trainer=CustomTrainer(
            func = lambda *args, **kwargs: None,
            num_nodes=1,
            resources_per_node={"cpu": "0.5",
                                "memory": "1Gi"}
        ),
        options=[
            Annotations({
                "remote.trainer.kubeflow.org/slurm-uri": slurm_script,
                "remote.trainer.kubeflow.org/script-uri": training_script
            })
        ],
    )
    client.wait_for_job_status(job_id, status={"Complete"}, timeout=36000)
    print(f"Rainerin training job finished: {job_id}")

@dsl.component(
    base_image="python:3.12",
    packages_to_install=['pandas==2.2.3']
)
def collect_results(
    part_0: Input[Dataset],
    part_1: Input[Dataset],
    part_2: Input[Dataset],
    part_3: Input[Dataset],
    part_4: Input[Dataset],
    part_5: Input[Dataset],
    part_6: Input[Dataset],
    part_7: Input[Dataset],
    part_8: Input[Dataset],
    part_9: Input[Dataset],
    combined: Output[Dataset]
):
    import pandas as pd
    all_parts = [part_0, part_1, part_2, part_3, part_4,
                 part_5, part_6, part_7, part_8, part_9]
    dfs = [pd.read_json(p.path, lines=True) for p in all_parts]
    pd.concat(dfs, ignore_index=True).to_json(combined.path, index=False, orient='records', lines=True)

@dsl.pipeline(name='old-health-pipeline')
def my_pipeline(
):
    parts = 10
    process_part = list(range(0, parts))
    
    data_url = "hf://datasets/AGBonnet/augmented-clinical-notes/augmented_notes_30K.jsonl"
    bucket_prefix = "health-pipeline-processed"
    bucket_augmented = "health-pipeline-augmented"
    data_name = "data.json"
    augmented_data_name = "augmented_data.json"
    slurm_script = "s3://health-pipeline-files/data_mod_vllm.sh"
    training_script_prefix = "data_mod"
    finetune_training_script = "s3://health-pipeline-files/finetune_train.py"
    finetune_slurm_script = "s3://health-pipeline-files/finetune_slurm.sh"

    fetch_task = fetch_data(data_url=data_url)
    fetch_task.set_caching_options(False)
    fetch_task.set_memory_request("10Gi")
    fetch_task.set_memory_limit("15Gi")
    fetch_task.set_cpu_request("1")
    fetch_task.set_cpu_limit("2")

    # Regular loop — KFP runs these in parallel automatically
    # since they share no dependencies with each other
    process_tasks = []
    train_model_tasks = []
    pull_tasks = []

    for i in range(parts):
        # No trailing comma — t is now the actual task object
        t = (
            process_split(
                input_data=fetch_task.outputs['dataset'],
                parts=parts,
                process_number=i,
            )
            .set_caching_options(False)
            .set_memory_request("10Gi").set_memory_limit("15Gi")
            .set_cpu_request("1").set_cpu_limit("2")
        )

        # Chain check_data after process_split by passing its output
        c = (
            check_data(input_data=t.outputs['processed'])
            .set_caching_options(False)
            .set_memory_request("2Gi").set_memory_limit("5Gi")
            .set_cpu_request("0.5").set_cpu_limit("0.5")
        )

        push_data_task = push_data(
            bucket_name=f"{bucket_prefix}-{i}",
            key=data_name,
            input_data=t.outputs['processed'],  
        ).after(c)  
        kubernetes.use_secret_as_env(
            push_data_task,
            secret_name="aws-secret",
            secret_key_to_env={
                "S3_ENDPOINT_URL": "endpoint",
                "AWS_ACCESS_KEY_ID": "aws_access_key_id",
                "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key",
            },
        )
        (push_data_task
            .set_caching_options(False)
            .set_memory_request("2Gi").set_memory_limit("5Gi")
            .set_cpu_request("0.5").set_cpu_limit("0.5")
        )

        train_model_task = train_model(
            slurm_script=slurm_script,
            training_script_prefix=training_script_prefix,
            process_number=i,
            bucket_prefix=bucket_prefix
        ).after(push_data_task)
        (train_model_task
            .set_caching_options(False)
            .set_memory_request("1Gi")
            .set_memory_limit("1Gi")
            .set_cpu_request("0.5")
            .set_cpu_limit("0.5")
        )

        pull_data_task = pull_data(
            bucket_name=f"{bucket_prefix}-{i}",
            key=augmented_data_name,  # or c.outputs['...'] if check_data transforms the data
        ).after(train_model_task)
        kubernetes.use_secret_as_env(
            pull_data_task,
            secret_name="aws-secret",
            secret_key_to_env={
                "S3_ENDPOINT_URL": "endpoint",
                "AWS_ACCESS_KEY_ID": "aws_access_key_id",
                "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key",
            },
        )
        (pull_data_task
            .set_caching_options(False)
            .set_memory_request("10Gi")
            .set_memory_limit("15Gi")
            .set_cpu_request("1")
            .set_cpu_limit("2")
        )

        #process_tasks.append(t)
        #check_tasks.append(c) #pitäisikö tämä poistaa kokonaan?
        #train_model_tasks.append(train_model_task)
        pull_tasks.append(pull_data_task)

    # Explicit fan-in — no dsl.Collected, no bug
    collect_task = collect_results(
        part_0=pull_tasks[0].outputs['output_data'],
        part_1=pull_tasks[1].outputs['output_data'],
        part_2=pull_tasks[2].outputs['output_data'],
        part_3=pull_tasks[3].outputs['output_data'],
        part_4=pull_tasks[4].outputs['output_data'],
        part_5=pull_tasks[5].outputs['output_data'],
        part_6=pull_tasks[6].outputs['output_data'],
        part_7=pull_tasks[7].outputs['output_data'],
        part_8=pull_tasks[8].outputs['output_data'],
        part_9=pull_tasks[9].outputs['output_data'],
    ).after(*train_model_tasks)
    collect_task.set_caching_options(False).set_memory_request("10Gi").set_memory_limit("15Gi").set_cpu_request("1").set_cpu_limit("2")

    check_task = check_data(input_data=collect_task.outputs['combined'])
    check_task.set_caching_options(False).set_memory_request("10Gi").set_memory_limit("15Gi").set_cpu_request("1").set_cpu_limit("2")

    push_augmented_data_task = push_data(
        bucket_name=bucket_augmented,
        key=augmented_data_name,
        input_data=collect_task.outputs['combined'],  
    ).after(check_task)  
    kubernetes.use_secret_as_env(
        push_augmented_data_task,
        secret_name="aws-secret",
        secret_key_to_env={
            "S3_ENDPOINT_URL": "endpoint",
            "AWS_ACCESS_KEY_ID": "aws_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key",
        },
    )
    (push_augmented_data_task
        .set_caching_options(False)
        .set_memory_request("10Gi").set_memory_limit("15Gi")
        .set_cpu_request("1").set_cpu_limit("2")
    )

    finetune_model_task = finetune_model(
        slurm_script=finetune_slurm_script,
        training_script=finetune_training_script
    ).after(push_augmented_data_task)
    (finetune_model_task
        .set_caching_options(False)
        .set_memory_request("1Gi")
        .set_memory_limit("1Gi")
        .set_cpu_request("0.5")
        .set_cpu_limit("0.5")
    )

if __name__ == "__main__":
    # Compile the pipeline into a YAML file
    compiler.Compiler().compile(my_pipeline, 'old-health-pipeline.yaml')