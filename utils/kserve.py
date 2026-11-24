# utils/kserve.py
#
# The project's KServe resources. KServe reads models from the project's MLflow bucket,
# so it uses the MLflow server's LUMI-O keys (Secret mlflow-server-secret), not your own credentials.

from kubernetes import client

from utils import k8s

CREDENTIALS = "s3creds"
SERVICE_ACCOUNT = "kserve-sa"
MODEL_CACHE = "kserve-mount-cache"
ANNOTATIONS = {
    "serving.kserve.io/s3-endpoint": "https://lumidata.eu",
    "serving.kserve.io/s3-usehttps": "1",
    "serving.kserve.io/s3-region": "eu-north-1",
    "serving.kserve.io/s3-useanoncredential": "false",
}


def update_credentials():
    """Copy the MLflow server's LUMI-O keys to s3creds. Also run after the MLflow keys are renewed."""
    keys = k8s.load_secret("mlflow-server-secret")
    secret = client.V1Secret(
        metadata=client.V1ObjectMeta(name=CREDENTIALS, annotations=ANNOTATIONS),
        string_data={key: keys[key] for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")},
    )
    if k8s.exists(k8s.v1.read_namespaced_secret, CREDENTIALS):
        k8s.v1.patch_namespaced_secret(CREDENTIALS, k8s.namespace, secret)
    else:
        k8s.v1.create_namespaced_secret(k8s.namespace, secret)
    print(f"✓ {CREDENTIALS} updated from mlflow-server-secret")


def setup():
    """Create the KServe resources once per project: s3creds, the ServiceAccount and the model cache PVC."""
    update_credentials()

    if k8s.exists(k8s.v1.read_namespaced_service_account, SERVICE_ACCOUNT):
        print(f"✓ ServiceAccount {SERVICE_ACCOUNT} already exists")
    else:
        k8s.v1.create_namespaced_service_account(
            k8s.namespace,
            client.V1ServiceAccount(
                metadata=client.V1ObjectMeta(name=SERVICE_ACCOUNT),
                secrets=[client.V1ObjectReference(name=CREDENTIALS)],
            ),
        )
        print(f"✓ ServiceAccount {SERVICE_ACCOUNT} created")

    if k8s.exists(k8s.v1.read_namespaced_persistent_volume_claim, MODEL_CACHE):
        print(f"✓ PVC {MODEL_CACHE} already exists")
    else:
        k8s.v1.create_namespaced_persistent_volume_claim(
            k8s.namespace,
            client.V1PersistentVolumeClaim(
                metadata=client.V1ObjectMeta(name=MODEL_CACHE),
                spec=client.V1PersistentVolumeClaimSpec(
                    access_modes=["ReadWriteOnce"],
                    resources=client.V1ResourceRequirements(requests={"storage": "1Gi"}),
                ),
            ),
        )
        print(f"✓ PVC {MODEL_CACHE} created")
