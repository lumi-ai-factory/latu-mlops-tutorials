# utils/mlflow_server.py
#
# LUMI-O keys of the project's MLflow server (Secret mlflow-server-secret). KServe uses the same keys.
# Every Kubeflow project gets its own MLflow automatically; it starts once this Secret exists.

from datetime import datetime, timezone
import re

import boto3
import requests
from botocore.exceptions import ClientError
from kubernetes import client

from utils import k8s, kserve

SECRET = "mlflow-server-secret"
LUMI_O = {"endpoint_url": "https://lumidata.eu", "region_name": "lumi-prod"}


def bucket_name() -> str:
    """The project's MLflow bucket, from the namespace's csc_project label (the same for every member)."""
    labels = k8s.v1.read_namespace(k8s.namespace).metadata.labels or {}
    if "csc_project" not in labels:
        raise RuntimeError(f"Namespace {k8s.namespace} has no csc_project label. Ask the Kubeflow admins.")
    return re.sub(r"[^a-z0-9.-]", "-", f"{labels['csc_project']}-mlflow".lower())


def _s3(access_key: str, secret_key: str):
    return boto3.client("s3", aws_access_key_id=access_key, aws_secret_access_key=secret_key, **LUMI_O)


def create_secret(lumi_o_access_key: str):
    """
    Create the Secret once per project. Asks for the LUMI-O secret key, so it is not saved in the
    notebook. Creates the bucket if needed, which also checks the keys.
    """
    if k8s.exists(k8s.v1.read_namespaced_secret, SECRET):
        print("✓ MLflow server secret already exists, skipping.")
        return

    k8s.require_filled(lumi_o_access_key=lumi_o_access_key)
    lumi_o_secret_key = k8s.ask_secret("LUMI-O secret key")
    bucket = bucket_name()
    s3 = _s3(lumi_o_access_key, lumi_o_secret_key)
    try:
        s3.head_bucket(Bucket=bucket)
        print(f"✓ Bucket {bucket} already exists")
    except ClientError as e:
        if e.response["Error"]["Code"] not in ("404", "NoSuchBucket"):
            raise
        s3.create_bucket(Bucket=bucket)
        print(f"✓ Bucket {bucket} created")

    k8s.create_secret(
        SECRET,
        {"AWS_ACCESS_KEY_ID": lumi_o_access_key, "AWS_SECRET_ACCESS_KEY": lumi_o_secret_key, "MLFLOW_BUCKET": bucket},
    )
    print("✓ MLflow server secret created")


def renew_keys(lumi_o_access_key: str):
    """
    Replace the keys (e.g. before they expire), restart MLflow and update KServe's copy. Asks for the
    new LUMI-O secret key. The new keys are tested first.
    """
    k8s.require_filled(lumi_o_access_key=lumi_o_access_key)
    lumi_o_secret_key = k8s.ask_secret("LUMI-O secret key")
    bucket = k8s.load_secret(SECRET)["MLFLOW_BUCKET"]
    _s3(lumi_o_access_key, lumi_o_secret_key).head_bucket(Bucket=bucket)  # fails here if the keys cannot reach the bucket

    k8s.patch_secret(SECRET, {"AWS_ACCESS_KEY_ID": lumi_o_access_key, "AWS_SECRET_ACCESS_KEY": lumi_o_secret_key})

    # Same as "Restart rollout" in the web console
    restarted = {"kubectl.kubernetes.io/restartedAt": datetime.now(timezone.utc).isoformat()}
    client.AppsV1Api().patch_namespaced_deployment(
        "mlflow", k8s.namespace, {"spec": {"template": {"metadata": {"annotations": restarted}}}}
    )
    print("✓ MLflow server LUMI-O keys updated and MLflow restarted")
    kserve.update_credentials()


def check():
    """Print whether the project's MLflow server is running."""
    try:
        health = requests.get("http://mlflow:5000/health", timeout=10).text
    except requests.RequestException as e:
        health = str(e)
    print("✓ MLflow is running" if health == "OK" else f"✗ MLflow is not running yet: {health}")
