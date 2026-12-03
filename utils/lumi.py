# utils/lumi.py

from pathlib import Path

import firecrest as fc
from kubernetes import client

from utils import k8s

# Set by the `remote` runtime: the Slurm job ID, and the credential Secret the job ran with
JOB_ID_ANNOTATION = "remote.trainer.kubeflow.org/job-id"
CREDENTIALS_ANNOTATION = "remote.trainer.kubeflow.org/credentials"


CSC_TOKEN_URL = "https://user-auth.csc.fi/idp/profile/oidc/token"


class StaticTokenAuth:
    def __init__(self, token: str):
        self._token = token

    def get_access_token(self) -> str:
        return self._token


def firecrest_auth(secret: dict):
    """
    FirecREST authorization from a credential Secret, chosen like the `remote` runtime does:
    the robot account if the Secret has one, otherwise the personal FirecREST token.

    Args:
        secret: Contents of the credential Secret, from k8s.load_secret().
    """
    if secret.get("FIRECREST_CLIENT_ID") and secret.get("FIRECREST_CLIENT_SECRET"):
        # Gets a new token whenever the old one is about to expire
        return fc.ClientCredentialsAuth(secret["FIRECREST_CLIENT_ID"], secret["FIRECREST_CLIENT_SECRET"], CSC_TOKEN_URL)
    return StaticTokenAuth(secret["FIRECREST_TOKEN"])


def get_trainjob_annotations(trainjob_name: str) -> dict:
    """
    Get the annotations of a TrainJob.

    Args:
        trainjob_name: TrainJob name, as returned by TrainerClient().train().
    """
    trainjob = client.CustomObjectsApi().get_namespaced_custom_object(
        group="trainer.kubeflow.org",
        version="v1alpha1",
        namespace=k8s.namespace,
        plural="trainjobs",
        name=trainjob_name,
    )
    return trainjob["metadata"].get("annotations", {})


def _print_log_tail(logs: dict[str, str], num_lines: int):
    """
    Print the end of the fetched logs, to show at a glance why the job failed.

    Args:
        logs: Contents of the fetched log files, keyed by "out" and "err". A key is
            missing if that file could not be read.
        num_lines: Lines shown from the end of the logs.
    """
    labels = {"out": "OUTPUT", "err": "ERROR"}

    # logs keeps the fetch order, so the error log comes last, next to where the reader looks first
    for suffix, content in logs.items():
        lines = content.rstrip().splitlines()[-num_lines:]
        print(f"\n===== Slurm {labels[suffix]} LOG (.{suffix}), last {len(lines)} lines =====")
        print("\n".join(lines) if lines else "(empty)")


def fetch_slurm_logs(trainjob_name: str, output_dir: str = ".", num_lines: int = 20):
    """
    Fetch the output and error logs of the Slurm job behind a TrainJob run with
    the `remote` runtime from LUMI via FirecREST. Save them to output_dir and print
    the job state and the end of the logs.

    Args:
        trainjob_name: TrainJob name, as returned by TrainerClient().train().
        output_dir: Directory for the log files. Defaults to the notebook's directory.
        num_lines: Lines shown from the end of the logs.
    """
    annotations = get_trainjob_annotations(trainjob_name)
    slurm_job_id = annotations.get(JOB_ID_ANNOTATION)
    if not slurm_job_id:
        print(f"No Slurm job ID found for TrainJob {trainjob_name}.")
        print("The job was never submitted to LUMI, so the reason for the failure is in the pod logs.")
        return

    # The job and its log files belong to the owner of the FirecREST credentials the job ran with
    secret_name = annotations[CREDENTIALS_ANNOTATION]
    secret = k8s.load_secret(secret_name)
    machine = secret["FIRECREST_MACHINE"]

    auth = firecrest_auth(secret)
    fc_client = fc.v2.Firecrest(
        firecrest_url=secret["FIRECREST_URL"],
        authorization=auth,
    )

    try:
        job = fc_client.job_info(machine, slurm_job_id)[0]
    except fc.FirecrestException as e:
        # A robot account gets new tokens itself, so only a personal token can expire
        if isinstance(auth, StaticTokenAuth) and e.responses and e.responses[-1].status_code == 401:
            print(f"The FirecREST token in {secret_name} has expired. Update it in 01_Credentials.ipynb.")
            return
        raise

    status = job["status"]
    job_dir = job["workingDirectory"]

    print(f"Slurm job ID:      {slurm_job_id}")
    print(f"State:             {status['state']}")
    print(f"Exit code:         {status.get('exitCode')}")
    print(f"Reason:            {status.get('stateReason')}")
    print(f"Working directory: {job_dir}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    logs = {}

    for suffix in ("out", "err"):
        # File names must match the #SBATCH --output and --error lines in the Slurm script
        file_name = f"firecrest-{slurm_job_id}.{suffix}"
        try:
            # view() returns files up to 5 MB
            logs[suffix] = fc_client.view(machine, f"{job_dir}/{file_name}")
        except fc.FirecrestException as e:
            print(f"Could not read {file_name}: {e}")
            continue

        local_path = Path(output_dir) / file_name
        local_path.write_text(logs[suffix])
        print(f"Saved {local_path}")

    _print_log_tail(logs, num_lines)
