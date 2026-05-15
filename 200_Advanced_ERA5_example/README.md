# Setting up environment for Advanced ERA5 examples
To run Advanced ERA5 examples you mush get access to LUMI-K and set up some secrets. These are needed for our custom Remote Trainer runtime and running Kubeflow Pipelines (KFP).

### Create secrets for running custom training opeartor

Notebook 201 assumes you have created your FirecREST and LUMI-O credentials as following key-value pairs into OpenShift secrets firecrest-secret:

FIRECREST_URL: https://api.lumi.csc.fi/v1
FIRECREST_TOKEN: <your firecrest access token>
FIRECREST_MACHINE: lumi
FIRECREST_LOCAL_SCRIPT_FILE: <your slurm script>
FIRECREST_LOCAL_FILE_TO_MOVE: <your training script>
FIRECREST_REMOTE_PATH: <path to your home or project scratch directory for SLURM OUTPUTS>
FIRECREST_REMOTE_FILE_PATH: <path to your home or project scratch directory for TRAINING SCRIPT AND DATA>
FIRECREST_ACCOUNT: <your LUMI project as 'project_xxxxxxxxxx'>
And aws-secret

AWS_ACCESS_KEY_ID: 
AWS_SECRET_ACCESS_KEY: 
S3_ENDPOINT_URL: https://lumidata.eu
S3_REGION: lumi-prod

Use OpenShift web console (LUMI-K Devel-5) to create Secrets under your kf- namespace Workloads -> Secrets to create firecrest-secret and aws-secret containing Key/Value Secrets mentioned above, or modify and `oc apply -f secrets.yaml` yaml-file in `yaml-components` directory if you prefer terminal usage. In that case, you have to have `oc` installed ([follow there instructions](https://docs.lumi-supercomputer.eu/runjobs/lumi-k/getting-started/lumik_cli/)) and you have to be logged in into OpenShift. More info about OpenShift components and how to install them can be found from [docs.lumisupercomputer.eu](https://docs.lumi-supercomputer.eu/runjobs/lumi-k/usage/kube_concepts/)

### Create account to ECMWF (For upcoming 204 notebook)

If you want to collect other datasets or different time frame than provided with these instructs, you can create account to [ECMWF](https://www.ecmwf.int/) site and follow instructions from notebook `204_ERA5_Fetch_and_clean_2025_ERA5_data.ipynb`
Login and verify email, go to Your Profile and accept all the following licences

![Image](CDS_API_licences_to_approve.png "Image")
 
Copy the CDS API access key from Your Profile -> API Key section to `CDSAPI_KEY` variable in the `00-Initizing_notebook_environment.ipynb` notebook.

More instruction about managing with CDS API [can be found from here](https://confluence.ecmwf.int/display/CKB/How+to+download+ERA5#HowtodownloadERA5-4-DownloadERA5familydatathroughtheCDSAPI), but it's not needed for this example.
