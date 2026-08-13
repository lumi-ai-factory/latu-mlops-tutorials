# utils/kfp.py

from kfp import kubernetes

def attach_aws_secret(task):
    kubernetes.use_secret_as_env(
        task,
        secret_name="aws-secret",
        secret_key_to_env={
            "S3_ENDPOINT_URL": "S3_ENDPOINT_URL",
            "AWS_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY",
            "AWS_S3_SIGNATURE_VERSION": "AWS_S3_SIGNATURE_VERSION"
        },
    )


def attach_firecrest_secret(task):
    kubernetes.use_secret_as_env(
        task,
        secret_name="firecrest-secret",
        secret_key_to_env={
            "FIRECREST_URL": "FIRECREST_URL",
            "FIRECREST_TOKEN": "FIRECREST_TOKEN",
            "FIRECREST_MACHINE": "FIRECREST_MACHINE",
            "FIRECREST_REMOTE_PATH": "FIRECREST_REMOTE_PATH",
            "FIRECREST_REMOTE_FILE_PATH": "FIRECREST_REMOTE_FILE_PATH",
            "FIRECREST_ACCOUNT": "FIRECREST_ACCOUNT",
        },
    )


def attach_mlflow_secret(task):
    kubernetes.use_secret_as_env(
        task,
        secret_name="mlflow-secret",
        secret_key_to_env={
            "MLFLOW_TRACKING_URI": "MLFLOW_TRACKING_URI",
            "MLFLOW_TRACKING_USERNAME": "MLFLOW_TRACKING_USERNAME",
            "MLFLOW_TRACKING_PASSWORD": "MLFLOW_TRACKING_PASSWORD",
        },
    )