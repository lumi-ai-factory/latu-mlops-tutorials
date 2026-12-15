# utils/credentials.py
#
# LUMI credentials: FirecREST and LUMI-O keys in a credential Secret, either your own (lumi-<you>:
# your LUMI-O keys, and your FirecREST token if you run LUMI jobs as yourself) or the project's
# robot account (lumi-robot).
# LUMI jobs run as the owner of the FirecREST credentials, so every job names the Secret it uses
# (annotation remote.trainer.kubeflow.org/credentials). There is no shared default.
# Every job also names its user (annotation remote.trainer.kubeflow.org/user, required with
# lumi-robot), which names the job's folder on LUMI.

import os
import re

from kubernetes import client

from utils import k8s

ROBOT_SECRET = "lumi-robot"


def user() -> str:
    """Your Kubeflow username: the user who created this workspace."""
    # NB_PREFIX is /workspace/connect/<namespace>/<workspace>/jupyterlab/
    workspace = os.environ["NB_PREFIX"].strip("/").split("/")[-2]
    ws = client.CustomObjectsApi().get_namespaced_custom_object("kubeflow.org", "v1beta1", k8s.namespace, "workspaces", workspace)
    return ws["metadata"]["annotations"]["workspaces.kubeflow.org/created-by"]


def secret_name() -> str:
    """Your credential Secret, e.g. lumi-jdoe."""
    return ("lumi-" + re.sub(r"[^a-z0-9]+", "-", user().lower()).strip("-"))[:63].rstrip("-")


def create(lumi_project: str, remote_path: str, lumi_o_access_key: str):
    """
    Create your credential Secret once: your LUMI-O keys, and your FirecREST token if you run
    LUMI jobs as yourself. Asks for the LUMI-O secret key and the token, so they are not saved in
    the notebook. Without a token, run LUMI jobs with lumi-robot; add a token later with update_token().
    """
    name = secret_name()
    if k8s.exists(k8s.v1.read_namespaced_secret, name):
        print(f"✓ {name} already exists, skipping. Use update_token() for a new FirecREST token.")
        return

    k8s.require_filled(lumi_project=lumi_project, remote_path=remote_path, lumi_o_access_key=lumi_o_access_key)
    lumi_o_secret_key = k8s.ask_secret("LUMI-O secret key")
    firecrest_token = k8s.ask_secret("FirecREST token (press Enter to skip if you run LUMI jobs with lumi-robot)", optional=True)

    data = _lumi_keys(lumi_project, remote_path, lumi_o_access_key, lumi_o_secret_key)
    if firecrest_token:
        data["FIRECREST_TOKEN"] = firecrest_token
    k8s.create_secret(name, data)

    if firecrest_token:
        print(f"✓ {name} created")
    else:
        print(f"✓ {name} created without a FirecREST token: run LUMI jobs with {ROBOT_SECRET}, or add a token with update_token()")


def create_robot(robot_id: str, lumi_project: str, remote_path: str, lumi_o_access_key: str):
    """
    Create the project's robot account Secret lumi-robot once. Asks for the robot account
    password and the LUMI-O secret key, so they are not saved in the notebook.
    """
    if k8s.exists(k8s.v1.read_namespaced_secret, ROBOT_SECRET):
        print(f"✓ {ROBOT_SECRET} already exists, skipping")
        return

    k8s.require_filled(
        robot_id=robot_id, lumi_project=lumi_project, remote_path=remote_path, lumi_o_access_key=lumi_o_access_key
    )
    robot_password = k8s.ask_secret("Robot account password")
    lumi_o_secret_key = k8s.ask_secret("LUMI-O secret key")

    k8s.create_secret(
        ROBOT_SECRET,
        {
            "FIRECREST_CLIENT_ID": robot_id,
            "FIRECREST_CLIENT_SECRET": robot_password,
            **_lumi_keys(lumi_project, remote_path, lumi_o_access_key, lumi_o_secret_key),
        },
    )
    print(f"✓ {ROBOT_SECRET} created")


def _lumi_keys(lumi_project: str, remote_path: str, lumi_o_access_key: str, lumi_o_secret_key: str) -> dict:
    """The keys every credential Secret has besides its FirecREST credentials: LUMI project and LUMI-O."""
    return {
        "FIRECREST_URL": "https://api.lumi.csc.fi/v1",
        "FIRECREST_MACHINE": "lumi",
        "FIRECREST_ACCOUNT": lumi_project,
        "FIRECREST_REMOTE_PATH": remote_path.rstrip("/"),  # the runner adds /kf_output/...
        "S3_ENDPOINT_URL": "https://lumidata.eu",
        "S3_REGION": "lumi-prod",
        "AWS_ACCESS_KEY_ID": lumi_o_access_key,
        "AWS_SECRET_ACCESS_KEY": lumi_o_secret_key,
        "AWS_EC2_METADATA_DISABLED": "true",
        "AWS_S3_SIGNATURE_VERSION": "s3v4",
    }


def update_token():
    """Add or replace the FirecREST token in your credential Secret (it expires every 24 hours). Asks for the token."""
    name = secret_name()
    k8s.patch_secret(name, {"FIRECREST_TOKEN": k8s.ask_secret("FirecREST token")})
    print(f"✓ FirecREST token updated in {name}")


def load() -> dict:
    """Your credentials, e.g. for a boto3 client in a notebook."""
    return k8s.load_secret(secret_name())


def check():
    """Print whether your credential Secret exists."""
    name = secret_name()
    found = k8s.exists(k8s.v1.read_namespaced_secret, name)
    print(f"✓ {name} found" if found else f"✗ {name} not found, run 01_Credentials.ipynb")
