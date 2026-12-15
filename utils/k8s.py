# utils/k8s.py

from getpass import getpass
from pathlib import Path
import base64
from kubernetes import client, config
from kubernetes.client.exceptions import ApiException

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


def exists(read, name: str) -> bool:
    """
    Check whether an object exists in this namespace.

    Args:
        read: The read function, e.g. v1.read_namespaced_secret.
        name: Object name.
    """
    try:
        read(name, namespace)
        return True
    except ApiException as e:
        if e.status == 404:
            return False
        raise


def require_filled(**values: str):
    """
    Stop before anything is changed if a value is empty or still the notebook's placeholder.

    Args:
        values: The values to check, by name, e.g. lumi_o_access_key="...".
    """
    for name, value in values.items():
        if not value or not value.strip():
            raise ValueError(f"{name} is empty. Fill it in in the notebook cell.")
        if "<" in value or ">" in value or "your-" in value:
            raise ValueError(f"{name} is still the placeholder {value!r}. Replace it with your own value.")
        if value != value.strip():
            raise ValueError(f"{name} has spaces at the start or end. Copy it again without them.")


def ask_secret(name: str, optional: bool = False) -> str:
    """
    Ask for a secret value when the cell runs, so it is not saved in the notebook.

    Args:
        name: What to ask for, e.g. "LUMI-O secret key".
        optional: Allow an empty answer, which returns "".
    """
    value = getpass(f"{name}: ").strip()
    if not value and not optional:
        raise ValueError(f"{name} is empty.")
    return value
