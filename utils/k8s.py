# utils/k8s.py

from pathlib import Path
import base64
from kubernetes import client, config

config.load_incluster_config()

namespace = Path(
    "/var/run/secrets/kubernetes.io/serviceaccount/namespace"
).read_text().strip()

v1 = client.CoreV1Api()

def create_secret(secret_name: str, data: dict):
    """
    Create a Kubernetes Secret.

    Args:
        secret_name: Secret name.
        data: Dictionary of key-value pairs.
    """
    secret = client.V1Secret(
        metadata=client.V1ObjectMeta(name=secret_name),
        string_data=data,
    )

    return v1.create_namespaced_secret(
        namespace=namespace,
        body=secret,
    )

def load_secret(secret_name: str) -> dict:
    """
    Load a Kubernetes Secret.

    Returns:
        Dictionary containing decoded secret values.
    """
    secret = v1.read_namespaced_secret(
        name=secret_name,
        namespace=namespace,
    )

    return {
        key: base64.b64decode(value).decode()
        for key, value in secret.data.items()
    }
    
def patch_secret(secret_name: str, data: dict):
    """
    Update an existing Kubernetes Secret.

    Args:
        secret_name: Secret name.
        data: Dictionary of key-value pairs to update.
    """
    return v1.patch_namespaced_secret(
        name=secret_name,
        namespace=namespace,
        body={
            "stringData": data,
        },
    )