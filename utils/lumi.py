# utils/lumi.py

import firecrest as fc
from kubernetes import client

from . import k8s


class StaticTokenAuth:
    def __init__(self, token: str):
        self._token = token

    def get_access_token(self) -> str:
        return self._token


def get_slurm_job_id(trainjob_name: str) -> str | None:
    """
    Get the SLURM job ID of a TrainJob run with the Remote runtime.

    Args:
        trainjob_name: TrainJob name, as returned by TrainerClient().train().

    Returns:
        SLURM job ID, or None if the job was never submitted to LUMI.
    """
    trainjob = client.CustomObjectsApi().get_namespaced_custom_object(
        group="trainer.kubeflow.org",
        version="v1alpha1",
        namespace=k8s.namespace,
        plural="trainjobs",
        name=trainjob_name,
    )

    annotations = trainjob["metadata"].get("annotations", {})
    return annotations.get("remote.trainer.kubeflow.org/job-id")


def print_slurm_logs(trainjob_name: str, num_lines: int | None = 100):
    """
    Print the state and the output and error logs of the SLURM job behind
    a TrainJob run with the Remote runtime. The logs are fetched from LUMI
    via FirecREST.

    Args:
        trainjob_name: TrainJob name, as returned by TrainerClient().train().
        num_lines: Lines shown from the end of each log file. None shows the whole file.
    """
    slurm_job_id = get_slurm_job_id(trainjob_name)
    if not slurm_job_id:
        print(f"No SLURM job ID found for TrainJob {trainjob_name}.")
        print("The job was never submitted to LUMI, so the reason for the failure is in the pod logs.")
        return

    secret = k8s.load_secret("firecrest-secret")
    machine = secret["FIRECREST_MACHINE"]

    fc_client = fc.v2.Firecrest(
        firecrest_url=secret["FIRECREST_URL"],
        authorization=StaticTokenAuth(secret["FIRECREST_TOKEN"]),
    )

    try:
        job = fc_client.job_info(machine, slurm_job_id)[0]
    except fc.FirecrestException as e:
        if e.responses and e.responses[-1].status_code == 401:
            print("Your FirecREST token has expired. Update it in 00_Setup_env.ipynb.")
            return
        raise

    status = job["status"]
    job_dir = job["workingDirectory"]

    print(f"SLURM job ID:      {slurm_job_id}")
    print(f"State:             {status['state']}")
    print(f"Exit code:         {status.get('exitCode')}")
    print(f"Reason:            {status.get('stateReason')}")
    print(f"Working directory: {job_dir}")

    # File names must match the #SBATCH --output and --error lines in the SLURM script
    log_files = {
        "OUTPUT": f"{job_dir}/firecrest-{slurm_job_id}.out",
        "ERROR": f"{job_dir}/firecrest-{slurm_job_id}.err",
    }

    for label, log_path in log_files.items():
        print(f"\n===== SLURM {label} LOG: {log_path} =====")
        try:
            if num_lines:
                print(fc_client.tail(machine, log_path, num_lines=num_lines)["content"])
            else:
                print(fc_client.view(machine, log_path))
        except fc.FirecrestException as e:
            print(f"Could not read the file: {e}")
