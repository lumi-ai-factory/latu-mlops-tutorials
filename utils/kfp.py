# utils/kfp.py

from kfp import kubernetes


def attach_aws_secret(task, credentials):
    """Give the task the LUMI-O keys from a credential Secret (lumi-...), e.g. a pipeline parameter."""
    kubernetes.use_secret_as_env(
        task,
        secret_name=credentials,
        secret_key_to_env={
            "S3_ENDPOINT_URL": "S3_ENDPOINT_URL",
            "AWS_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY",
            "AWS_S3_SIGNATURE_VERSION": "AWS_S3_SIGNATURE_VERSION"
        },
    )
