from typing import List, NamedTuple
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
    packages_to_install=["boto3<1.36.0"]
)
def prepare_cwf(
    name: str,
    model: str,
    inputs: str,
    outputs: str,
    instructions_file_path: str,
    instructions_file_source: str,
    instructions_file: Output[Dataset]
    ):
    import os
    from urllib.parse import urlparse

    parsed = urlparse(instructions_file_source)
    if parsed.scheme != "s3":
        raise ValueError(f"instructions_file_source must be an s3 URL, got: {instructions_file_source}")

    instruction_file = parsed.path.lstrip("/")
    bucket = parsed.netloc

    print(f"Instructions file path: {instructions_file_source}")
    print(f"Instructions bucket: {bucket}")
    print(f"Instructions key: {instruction_file}")

    import boto3
    from botocore.client import Config

    os.environ["AWS_REQUEST_CHECKSUM_CALCULATION"] = "when_required"
    os.environ["AWS_RESPONSE_CHECKSUM_VALIDATION"] = "when_required"
    
    print("Collecting " + instruction_file + " from the bucket: " + bucket)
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
    s3.download_file(bucket, instruction_file, instructions_file.path)
    
    #os.makedirs(os.path.dirname(instructions_file.path) or ".", exist_ok=True)
    #with open(instructions_file.path, "w", encoding="utf-8") as f:
    #    f.write("")


@dsl.component(
    base_image="python:3.12",
    packages_to_install=["pyfirecrest", "boto3<1.36.0"]
)
def push_files_to_lumi(
    instructions_file: Input[Dataset],
    instructions_file_name: str,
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
    instructions_file = instructions_file.path + "/" + instructions_file_name

    files_to_upload = [instructions_file]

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
        print(f"Setting permissions for {full_remote_file_path} on {machine}")
        client.chmod(
            system_name=machine,
            path=full_remote_file_path,
            mode="760"
        )
        print(f"Permissions set for {full_remote_file_path} on {machine}")

    files = client.list_files(machine, remote_path)
    print(files)

@dsl.component(
    base_image="python:3.12",
    packages_to_install=["pyfirecrest", "boto3<1.36.0"]
)
def push_task_file_to_lumi(
    task_file: Input[Dataset],
    task_file_name: str,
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
            return self._token

    auth = StaticTokenAuth(token)
    client = fc.v2.Firecrest(
        firecrest_url=firecrest_url,
        authorization=auth,
        verify=True,
    )

    # Get the actual path string from the Dataset artifact
    task_file_path = os.path.join(task_file.path, task_file_name)

    print(f"Task file path: {task_file_path}")
    print(f"Filename: {task_file_name}")
    print(f"Remote path: {remote_path}")
    print(f"File exists: {os.path.exists(task_file_path)}")

    # Upload task file directly
    try:
        client.upload(
            system_name=machine,
            local_file=task_file_path,
            directory=remote_path,
            filename=task_file_name,
            account=account,
            blocking=True
        )
        print(f"✓ Uploaded {task_file_name} to {remote_path} on {machine}")
    except fc.FirecrestException as e:
        print(f"✗ FirecREST failed {task_file_name}: {e}")
        print(f"Responses: {[r.status_code for r in e.responses]}")
    except FileNotFoundError:
        print(f"✗ Local file missing: {task_file_path}")
    except Exception as e:
        print(f"✗ Unexpected: {task_file_name} -> {e}")

    # Set permissions for the task file
    full_remote_file_path = f"{remote_path}{task_file_name}"
    print(f"Setting permissions for {full_remote_file_path} on {machine}")
    client.chmod(
        system_name=machine,
        path=full_remote_file_path,
        mode="640"
    )
    print(f"Permissions set for {full_remote_file_path} on {machine}")

    files = client.list_files(machine, remote_path)
    print(f"Files in {remote_path}: {files}")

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

@dsl.component(
    base_image="python:3.12"
)
def make_indices(parts: int) -> List[int]:
    return list(range(parts))

# 2. Processor — handles one split, returns one processed dataset
@dsl.component(
    base_image="python:3.12",
    packages_to_install=["pandas==2.2.3"]
)
def process_split(
    input_data: Input[Dataset],
    parts: int,
    process_number: int,
    processed: Output[Dataset]
):
    import pandas as pd
    import json
    import tarfile
    import os
    import tempfile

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

    print(f"Processing chunk {process_number + 1}/{parts} with {len(chunk)} rows")
    print(chunk.shape)

    # Create temporary directory for individual item files
    with tempfile.TemporaryDirectory() as tmpdir:
        items_dir = os.path.join(tmpdir, "items")
        os.makedirs(items_dir, exist_ok=True)
        
        # Write each row as a separate JSON file
        for idx, row in chunk.iterrows():
            item_file = os.path.join(items_dir, f"input{process_number:02d}_{idx:06d}.json")
            with open(item_file, 'w') as f:
                json.dump(row.to_dict(), f)
        
        # Create tar.gz archive
        tar_path = os.path.join(processed.path, f"input_part_{process_number}.tar.gz")
        os.makedirs(processed.path, exist_ok=True)
        with tarfile.open(tar_path, "w:gz") as tar:
            for root, _, files in os.walk(items_dir):
                for fname in files:
                    fullpath = os.path.join(root, fname)
                    arcname = os.path.relpath(fullpath, items_dir)
                    tar.add(fullpath, arcname=arcname)
        
        print(f"✓ Created compressed archive with {len(chunk)} items: {tar_path}")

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
    packages_to_install=["pyfirecrest"]
)
def send_to_lumi_firecrest(
    remote_path: str,
    input_data: Input[Dataset]
):
    import firecrest as fc
    import os
    import logging

    token = os.environ.get("token")
    firecrest_url = os.environ.get("firecrest_url")
    machine = os.environ.get("machine")
    account = os.environ.get("account")

    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s:%(name)s:%(message)s",
    )
    logging.getLogger("firecrest").setLevel(logging.INFO)

    class StaticTokenAuth:
        def __init__(self, token: str):
            self._token = token

        def get_access_token(self) -> str:
            return self._token

    auth = StaticTokenAuth(token)
    client = fc.v2.Firecrest(
        firecrest_url=firecrest_url,
        authorization=auth,
        verify=True,
    )

    archive_dir = input_data.path
    if os.path.isdir(archive_dir):
        archive_files = [f for f in os.listdir(archive_dir) if f.endswith('.tar.gz')]
        if len(archive_files) != 1:
            raise RuntimeError(
                f"Expected exactly one .tar.gz archive in {archive_dir}, found: {archive_files}"
            )
        local_file = os.path.join(archive_dir, archive_files[0])
    else:
        local_file = archive_dir

    filename = os.path.basename(local_file)
    print(f"Uploading via Firecrest: {local_file} to {remote_path}")
    if not os.path.exists(local_file):
        raise FileNotFoundError(f"Local file not found: {local_file}")

    client.upload(
        system_name=machine,
        local_file=local_file,
        directory=remote_path,
        filename=filename,
        account=account,
        blocking=True,
    )
    print(f"✓ Firecrest uploaded {filename} to {remote_path}")
    remote_archive = os.path.join(remote_path, filename)
    stripped_filename = filename.replace('.tar.gz', '')
    target_path = os.path.join(remote_path, "input")

    try:
        # Check whether the target directory already exists before creating it.
        client.list_files(machine, target_path)
        print(f"Remote target directory already exists: {target_path}")
    except fc.FirecrestException:
        print(f"Remote target directory does not exist, creating: {target_path}")
        client.mkdir(
            system_name=machine,
            path=target_path,
            create_parents=False
        )

    client.extract(
        system_name=machine,
        source_path=remote_archive,
        target_path=target_path,
        account=account,
        blocking=True
    )

    print(f"✓ Archive extracted into {target_path}/{stripped_filename}")

@dsl.component(
    base_image="python:3.12",
    packages_to_install=["boto3<1.36.0"]
)
def fetch_slurm_script(
    slurm_s3_url: str,
    output_script: Output[Dataset]
):
    """Download a SLURM script from an s3:// URL into the component output path."""
    import os
    import boto3
    from urllib.parse import urlparse
    from botocore.client import Config

    parsed = urlparse(slurm_s3_url)
    if parsed.scheme != "s3":
        raise ValueError(f"Expected s3 URL, got: {slurm_s3_url}")
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")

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

    # Ensure output directory exists and download into the artifact path
    os.makedirs(os.path.dirname(output_script.path) or ".", exist_ok=True)
    s3.download_file(bucket, key, output_script.path)
    print(f"Downloaded SLURM script {slurm_s3_url} -> {output_script.path}")


@dsl.component(
    base_image="python:3.12",
    packages_to_install=["boto3<1.36.0"]
)
def modify_and_push_slurm_script(
    slurm_template: Input[Dataset],
    process_number: int,
    data_path: str,
    bucket_name: str,
    output_script_key: str,
    name: str,
    model: str,
    inputs: str,
    outputs: str,
    instructions_file_path: str,
    output_script: Output[Dataset],
    task_file: Output[Dataset]
) -> str:
    """Load a SLURM template, replace placeholders, create task.yaml, and upload to S3.

    The template supports these placeholders:
    - {{DATA_PATH}} -> data_path
    - {{PROCESS_NUMBER}} -> process_number

    The modified script and task.yaml are written to `output_script.path` and uploaded to S3
    under `bucket_name` with keys `output_script_key` and `task.yaml`.
    """
    import os
    from botocore.client import Config
    import boto3

    # Read template
    with open(slurm_template.path, 'r', encoding='utf-8') as f:
        tpl = f.read()

    print(f"Slurm scriptiin uitettava Data path: {data_path}")
    print(f"Process number: {process_number}")

    # Support double-brace {{...}} placeholders
    tpl = tpl.replace("{{DATA_PATH}}", data_path)
    tpl = tpl.replace("{{PROCESS_NUMBER}}", str(process_number))

    # Ensure output dir exists
    os.makedirs(os.path.dirname(output_script.path) or '.', exist_ok=True)
    with open(output_script.path, 'w', encoding='utf-8') as f:
        f.write(tpl)
    # Make executable
    try:
        os.chmod(output_script.path, 0o750)
    except Exception:
        pass

    # Create task.yaml content with per-part file patterns
    formatted_inputs = inputs.replace("input{*}.json", f"input0{process_number}_{{*}}.json")
    formatted_outputs = outputs.replace("output{*}.json", f"output0{process_number}_{{*}}.json")

    task_content = f"""---
name: {name}
model: {model}
inputs: \"{formatted_inputs}\"
outputs: \"{formatted_outputs}\"
instructions: \"{instructions_file_path}\"
"""
    # Ensure output dir exists and write task file with process_number in filename
    os.makedirs(task_file.path, exist_ok=True)
    task_filename = f"task_{process_number}.yaml"
    task_filepath = os.path.join(task_file.path, task_filename)
    with open(task_filepath, 'w', encoding='utf-8') as f:
        f.write(task_content)
    print(f"Created {task_filename} at {task_filepath}")

    # Upload both modified script and task.yaml to S3
    endpoint = os.environ.get('endpoint')
    aws_access_key_id = os.environ.get('aws_access_key_id')
    aws_secret_access_key = os.environ.get('aws_secret_access_key')

    s3 = boto3.client(
        's3',
        endpoint_url=endpoint,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        config=Config(signature_version='s3v4'),
    )

    print(f"Uploading modified SLURM script to s3://{bucket_name}/{output_script_key}")
    s3.create_bucket(Bucket=bucket_name)
    s3.upload_file(output_script.path, bucket_name, output_script_key)
    print(f"Uploaded modified script to s3://{bucket_name}/{output_script_key}")
    s3_uri = f"s3://{bucket_name}/{output_script_key}"

    return s3_uri

@dsl.component(
    base_image="python:3.12",
    packages_to_install=["boto3<1.36.0"]
)
def send_to_lumi_s3(
    bucket_name: str,
    key: str,
    input_data: Input[Dataset]
):
    import boto3
    from botocore.client import Config
    import os

    endpoint = os.environ.get("endpoint")
    aws_access_key_id = os.environ.get("aws_access_key_id")
    aws_secret_access_key = os.environ.get("aws_secret_access_key")

    archive_dir = input_data.path
    if os.path.isdir(archive_dir):
        archive_files = [f for f in os.listdir(archive_dir) if f.endswith('.tar.gz')]
        if len(archive_files) != 1:
            raise RuntimeError(
                f"Expected exactly one .tar.gz archive in {archive_dir}, found: {archive_files}"
            )
        local_file = os.path.join(archive_dir, archive_files[0])
    else:
        local_file = archive_dir

    filename = os.path.basename(local_file)
    print(f"Uploading via S3: {local_file} to bucket {bucket_name}/{key}")
    if not os.path.exists(local_file):
        raise FileNotFoundError(f"Local file not found: {local_file}")

    size = os.path.getsize(local_file)
    print(f"Local file size: {size} bytes")

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        config=Config(signature_version="s3v4"),
    )
    s3.create_bucket(Bucket=bucket_name)
    s3.upload_file(local_file, bucket_name, key)


# removed: push_data_to_lumi_for_part moved into process_split

@dsl.component(
    base_image="python:3.12",
    packages_to_install=["kubeflow", "boto3<1.36.0"]
)
def train_cwf(slurm_script: str, training_script: str):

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
    packages_to_install=['pandas==2.2.3',"pyfirecrest"]
)
def augment_with_structured_notes(
    input_data: Input[Dataset],
    remote_output_dir: str,
    augmented_data: Output[Dataset]
):
    import json
    import os
    import re
    import shutil
    import tempfile
    import time

    import firecrest as fc
    import pandas as pd

    with open(input_data.path, "r", encoding="utf-8") as handle:
        original_df = pd.read_json(handle, lines=True)

    print(original_df.shape)
    print(original_df.info())
    print(original_df)

    token = os.environ.get("token")
    firecrest_url = os.environ.get("firecrest_url")
    machine = os.environ.get("machine")
    account = os.environ.get("account")

    class StaticTokenAuth:
        def __init__(self, token: str):
            self._token = token

        def get_access_token(self) -> str:
            return self._token

    auth = StaticTokenAuth(token)
    client = fc.v2.Firecrest(
        firecrest_url=firecrest_url,
        authorization=auth,
        verify=True,
    )

    local_dir = tempfile.mkdtemp(prefix="remote_outputs_", dir="/tmp")
    try:
        output_files = []
        deadline = time.time() + 600
        while time.time() < deadline:
            try:
                entries = client.list_files(machine, remote_output_dir)
                output_files = [entry for entry in entries if entry.endswith(".json")]
                if len(output_files) >= len(original_df):
                    break
            except Exception as exc:
                print(f"Remote listing failed: {exc}")
            time.sleep(10)

        if len(output_files) < len(original_df):
            print(f"Only found {len(output_files)} output files for {len(original_df)} input rows; continuing with available files")

        for remote_file in output_files:
            filename = os.path.basename(remote_file)
            local_path = os.path.join(local_dir, filename)
            try:
                client.download(
                    system_name=machine,
                    source_path=remote_file,
                    target_path=local_path,
                    account=account,
                    blocking=True,
                )
            except Exception as exc:
                print(f"Failed to download {remote_file}: {exc}")

        downloaded_files = sorted(
            os.path.join(local_dir, name)
            for name in os.listdir(local_dir)
            if name.endswith(".json")
        )

        file_pattern = re.compile(r"output(\d+)_([0-9]+)\.json$")
        parsed_files = []
        for file_path in downloaded_files:
            match = file_pattern.search(os.path.basename(file_path))
            if match:
                parsed_files.append((int(match.group(1)), int(match.group(2)), file_path))
            else:
                parsed_files.append((10**9, 10**9, file_path))

        parsed_files.sort(key=lambda item: (item[0], item[1], item[2]))

        structured_notes = []
        for _, _, file_path in parsed_files[:len(original_df)]:
            try:
                with open(file_path, "r", encoding="utf-8") as handle:
                    content = handle.read().strip()
                if not content:
                    structured_notes.append("")
                    continue

                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    if "structured_note" in parsed:
                        structured_notes.append(parsed["structured_note"])
                    elif "response" in parsed:
                        structured_notes.append(parsed["response"])
                    elif "output_text" in parsed:
                        structured_notes.append(parsed["output_text"])
                    elif "text" in parsed:
                        structured_notes.append(parsed["text"])
                    else:
                        structured_notes.append(content)
                else:
                    structured_notes.append(content)
            except Exception as exc:
                print(f"Failed to parse {file_path}: {exc}")
                structured_notes.append("")

        while len(structured_notes) < len(original_df):
            structured_notes.append("")

        os.makedirs(os.path.dirname(augmented_data.path) or ".", exist_ok=True)
        augmented_df = original_df.copy()
        augmented_df["structured_note"] = structured_notes[:len(original_df)]
        augmented_df.to_json(augmented_data.path, index=False, orient="records", lines=True)
    finally:
        shutil.rmtree(local_dir, ignore_errors=True)

@dsl.pipeline(name='602_CWF-HEALTH-pipeline', description='Pipeline for generating structured notes from clinical data using CWF.')
def my_pipeline(
    name: str = "Clinical structured note generation",
    model: str = "Mistral-Small-3.2-24B-Instruct-2506", 
    inputs: str = "/scratch/project_462001101/pipeline_files/input/input{*}.json",
    outputs: str = "/scratch/project_462001101/pipeline_files/output/output{*}.json",
    instructions_file_source: str = "s3://health-pipeline-files/instructions.txt",
    slurm_script_cwf: str = "s3://health-pipeline-files/batch.sh",
    training_script_cwf: str = "s3://health-pipeline-files/script.py",
    parts: int = 10
):
    parts = max(1, parts)  # Ensure at least one part
    namespace: str = "kf-juha-test",

    task_file_name = "task.yaml"
    instructions_file_name = "instructions.txt"
    cwf_file_path = "/scratch/project_462001101/pipeline_files/"
    #cwf_file_path = inputs
    instructions_file_path = f"/scratch/project_462001101/pipeline_files/{instructions_file_name}"
    
    data_url = "hf://datasets/AGBonnet/augmented-clinical-notes/augmented_notes_30K.jsonl"
    bucket_prefix = "health-pipeline-processed"
    bucket_augmented = "health-pipeline-augmented"
    data_name = "data.json"
    augmented_data_name = "augmented_data.json"
    slurm_script = "s3://health-pipeline-files/data_mod_vllm.sh"
    training_script_prefix = "data_mod"
    finetune_training_script = "s3://health-pipeline-files/finetune_train.py"
    finetune_slurm_script = "s3://health-pipeline-files/finetune_slurm.sh"
    
    pvc_name = "health-data-pvc"
    raw_data_path = "/data/health_raw.csv"
    processed_data_path = "/data/processed.csv"

    prepare_cwf_task = prepare_cwf(
        name=name,
        model=model,
        inputs=inputs,
        outputs=outputs,
        instructions_file_path=instructions_file_path,
        instructions_file_source=instructions_file_source
    )
    kubernetes.use_secret_as_env(
        prepare_cwf_task,
        secret_name="aws-secret",
        secret_key_to_env={"S3_ENDPOINT_URL": "endpoint", 
                           "AWS_ACCESS_KEY_ID": "aws_access_key_id", 
                           "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key"}
    )
    prepare_cwf_task.set_caching_options(True)

    # Fetch SLURM template once (will be used to create per-chunk scripts)
    slurm_template_task = fetch_slurm_script(
        slurm_s3_url=slurm_script_cwf
        ).after(prepare_cwf_task)
    kubernetes.use_secret_as_env(
        slurm_template_task,
        secret_name="aws-secret",
        secret_key_to_env={
            "S3_ENDPOINT_URL": "endpoint",
            "AWS_ACCESS_KEY_ID": "aws_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key",
        },
    )
    slurm_template_task.set_caching_options(True)

    fetch_task = fetch_data(data_url=data_url).after(prepare_cwf_task)
    fetch_task.set_caching_options(True)
    fetch_task.set_memory_request("10Gi")
    fetch_task.set_memory_limit("15Gi")
    fetch_task.set_cpu_request("1")
    fetch_task.set_cpu_limit("2")

    push_instructions_file_to_lumi_task = push_files_to_lumi(
        instructions_file=prepare_cwf_task.outputs['instructions_file'],
        instructions_file_name=instructions_file_name,
        remote_path=cwf_file_path,
        ).after(prepare_cwf_task)
    kubernetes.use_secret_as_env(
        push_instructions_file_to_lumi_task,
        secret_name="firecrest-secret",
        secret_key_to_env={"FIRECREST_TOKEN": "token",
                           "FIRECREST_URL": "firecrest_url",
                           "FIRECREST_MACHINE": "machine",
                           "FIRECREST_ACCOUNT": "account"}
    )
    push_instructions_file_to_lumi_task.set_caching_options(True)

    indices_task = make_indices(parts=parts)
    with dsl.ParallelFor(indices_task.output) as i:
        process_task = process_split(input_data=fetch_task.outputs['dataset'], parts=parts, process_number=i)
        process_task.set_caching_options(True)
        process_task.set_memory_request("10Gi")
        process_task.set_memory_limit("15Gi")
        process_task.set_cpu_request("1")
        process_task.set_cpu_limit("2")

        firecrest_task = send_to_lumi_firecrest(
            remote_path=cwf_file_path,
            input_data=process_task.outputs['processed'],
        ).after(process_task)
        kubernetes.use_secret_as_env(
            firecrest_task,
            secret_name="firecrest-secret",
            secret_key_to_env={
                "FIRECREST_TOKEN": "token",
                "FIRECREST_URL": "firecrest_url",
                "FIRECREST_MACHINE": "machine",
                "FIRECREST_ACCOUNT": "account",
            },
        )
        firecrest_task.set_caching_options(True)
        firecrest_task.set_memory_request("2Gi")
        firecrest_task.set_memory_limit("5Gi")
        firecrest_task.set_cpu_request("0.5")
        firecrest_task.set_cpu_limit("0.5")

        s3_task = send_to_lumi_s3(
            bucket_name=f"{bucket_prefix}-{i}",
            key=f"part_{i}.tar.gz",
            input_data=process_task.outputs['processed'],
        ).after(process_task)
        kubernetes.use_secret_as_env(
            s3_task,
            secret_name="aws-secret",
            secret_key_to_env={
                "S3_ENDPOINT_URL": "endpoint",
                "AWS_ACCESS_KEY_ID": "aws_access_key_id",
                "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key",
            },
        )
        s3_task.set_caching_options(True)
        s3_task.set_memory_request("2Gi")
        s3_task.set_memory_limit("5Gi")
        s3_task.set_cpu_request("0.5")
        s3_task.set_cpu_limit("0.5")

        modified_slurm_task = modify_and_push_slurm_script(
            slurm_template=slurm_template_task.outputs['output_script'],
            process_number=i,
            data_path=f"{cwf_file_path}input/input0{i}_{{*}}.json",
            bucket_name=f"{bucket_prefix}-{i}",
            output_script_key=f"run_part_{i}.sh",
            name=name,
            model=model,
            inputs=inputs,
            outputs=outputs,
            instructions_file_path=instructions_file_path,
        ) #.after(push_files_to_lumi_task)
        kubernetes.use_secret_as_env(
            modified_slurm_task,
            secret_name="aws-secret",
            secret_key_to_env={
                "S3_ENDPOINT_URL": "endpoint",
                "AWS_ACCESS_KEY_ID": "aws_access_key_id",
                "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key",
            },
        )
        modified_slurm_task.set_caching_options(True)

        # Push task.yaml to LUMI after creating it
        push_task_file_task = push_task_file_to_lumi(
            task_file=modified_slurm_task.outputs['task_file'],
            task_file_name=f'task_{i}.yaml',
            remote_path=cwf_file_path,
        ).after(modified_slurm_task)
        kubernetes.use_secret_as_env(
            push_task_file_task,
            secret_name="firecrest-secret",
            secret_key_to_env={
                "FIRECREST_TOKEN": "token",
                "FIRECREST_URL": "firecrest_url",
                "FIRECREST_MACHINE": "machine",
                "FIRECREST_ACCOUNT": "account",
            },
        )
        push_task_file_task.set_caching_options(True)

        # Use the computed S3 path for the modified SLURM script (ensure upload completed with .after)
        computed_slurm_s3 = f"s3://{bucket_prefix}-{i}/run_part_{i}.sh"
        train_cwf_task = train_cwf(
                slurm_script=computed_slurm_s3,
                training_script=training_script_cwf
            ).after(firecrest_task, modified_slurm_task)
        (train_cwf_task
            .set_caching_options(True)
            .set_memory_request("1Gi")
            .set_memory_limit("1Gi")
            .set_cpu_request("0.5")
            .set_cpu_limit("0.5")
        )

    # Combine the per-part outputs into one augmented dataset with structured_note.
    augment_task = augment_with_structured_notes(
        input_data=fetch_task.outputs['dataset'],
        remote_output_dir=f"{cwf_file_path}output/",
    ).after(train_cwf_task)
    kubernetes.use_secret_as_env(
        augment_task,
        secret_name="firecrest-secret",
        secret_key_to_env={
            "FIRECREST_TOKEN": "token",
            "FIRECREST_URL": "firecrest_url",
            "FIRECREST_MACHINE": "machine",
            "FIRECREST_ACCOUNT": "account",
        },
    )
    augment_task.set_caching_options(False)
    augment_task.set_memory_request("10Gi")
    augment_task.set_memory_limit("15Gi")
    augment_task.set_cpu_request("1")
    augment_task.set_cpu_limit("2")

    check_task = check_data(input_data=augment_task.outputs['augmented_data'])
    check_task.set_caching_options(False).set_memory_request("10Gi").set_memory_limit("15Gi").set_cpu_request("1").set_cpu_limit("2")

    push_augmented_data_task = push_data(
        bucket_name=bucket_augmented,
        key=augmented_data_name,
        input_data=augment_task.outputs['augmented_data'],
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

"""
   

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
    """

if __name__ == "__main__":
    # Compile the pipeline into a YAML file
    compiler.Compiler().compile(my_pipeline, '602_CWF-HEALTH-pipeline.yaml')