# utils/credentials.py
#
# Your own LUMI credentials: FirecREST token and LUMI-O keys in the Secret lumi-<you>.
# LUMI jobs run as the owner of the FirecREST token, so every job names the Secret it uses
# (annotation remote.trainer.kubeflow.org/credentials). There is no shared default.

import os
import re

from kubernetes import client

from utils import k8s


def secret_name() -> str:
    """Your credential Secret, e.g. lumi-jane-doe-example-org, from the user who created this notebook server."""
    notebook = os.environ["NB_PREFIX"].rstrip("/").rsplit("/", 1)[-1]
    nb = client.CustomObjectsApi().get_namespaced_custom_object("kubeflow.org", "v1", k8s.namespace, "notebooks", notebook)
    user = nb["metadata"]["annotations"]["notebooks.kubeflow.org/creator"]
    return ("lumi-" + re.sub(r"[^a-z0-9]+", "-", user.lower()).strip("-"))[:63].rstrip("-")


def create(firecrest_token: str, lumi_project: str, remote_path: str, access_key: str, secret_key: str):
    """Create your credential Secret once. Later, refresh the token with update_token()."""
    name = secret_name()
    if k8s.exists(k8s.v1.read_namespaced_secret, name):
        print(f"✓ {name} already exists, skipping. Use update_token() for a new FirecREST token.")
        return

    k8s.require_filled(
        firecrest_token=firecrest_token,
        lumi_project=lumi_project,
        remote_path=remote_path,
        access_key=access_key,
        secret_key=secret_key,
    )
    k8s.create_secret(
        name,
        {
            "FIRECREST_URL": "https://api.lumi.csc.fi/v1",
            "FIRECREST_MACHINE": "lumi",
            "FIRECREST_TOKEN": firecrest_token,
            "FIRECREST_ACCOUNT": lumi_project,
            "FIRECREST_REMOTE_PATH": remote_path,
            "S3_ENDPOINT_URL": "https://lumidata.eu",
            "S3_REGION": "lumi-prod",
            "AWS_ACCESS_KEY_ID": access_key,
            "AWS_SECRET_ACCESS_KEY": secret_key,
            "AWS_EC2_METADATA_DISABLED": "true",
            "AWS_S3_SIGNATURE_VERSION": "s3v4",
        },
    )
    print(f"✓ {name} created")


def update_token(firecrest_token: str):
    """Replace the FirecREST token in your credential Secret (it expires every 24 hours)."""
    k8s.require_filled(firecrest_token=firecrest_token)
    name = secret_name()
    k8s.patch_secret(name, {"FIRECREST_TOKEN": firecrest_token})
    print(f"✓ FirecREST token updated in {name}")


def load() -> dict:
    """Your credentials, e.g. for a boto3 client in a notebook."""
    return k8s.load_secret(secret_name())


def check():
    """Print whether your credential Secret exists."""
    name = secret_name()
    found = k8s.exists(k8s.v1.read_namespaced_secret, name)
    print(f"✓ {name} found" if found else f"✗ {name} not found, run 01_Credentials.ipynb")
