# 🛠️ LUMI AI Factory: Introduction to LATU

This course introduces LATU (LUMI AI Training & Use), the MLOps service of LUMI AI Factory, and demonstrates how to build an end-to-end machine learning workflow using Kubeflow, LUMI, LUMI-O, MLflow, and KServe.

The best part? You get all these tools working together in one place, in a simple and practical way!

## 💡 Why LATU?

Compared with logging in to LUMI and running `sbatch` yourself:

- **No LUMI login:** you start LUMI jobs from notebooks and pipelines in Kubeflow. The `remote` runtime copies your scripts to LUMI, submits the Slurm job and follows it.
- **Tracked runs:** every training run logs its parameters, metrics and model to your Kubeflow project's own MLflow, which the whole project can see.
- **Repeatable workflows:** a Kubeflow pipeline chains data preparation, training on LUMI and model deployment, and you rerun it with new parameters.

```mermaid
flowchart LR
    W["Workspace or pipeline<br/>in Kubeflow"] -- "data, scripts" --> O[("LUMI-O")]
    W -- "starts a TrainJob" --> R["remote runtime"]
    O -- "scripts" --> R
    R -- "FirecREST" --> S["Slurm job on LUMI"]
    O -- "data" --> S
    S -- "results" --> O
    S -- "metrics, model" --> M["MLflow<br/>in your Kubeflow project"]
    M -- "model" --> K["KServe"]
```

## 🎯 What You Will Learn

The course follows a practical example: a model that flags days of extreme weather, such as heatwaves, in ERA5 climate data. You will build this workflow:

`ERA5 → Preprocessing → LUMI-O → Training on LUMI → MLflow → KServe`

You will learn how to:

- 📥 Fetch and preprocess ERA5 climate data
- 💾 Store data and artifacts in LUMI-O
- 🚀 Run training jobs on LUMI using FirecREST and Kubeflow Trainer
- 📈 Track experiments and models with MLflow
- 🔄 Build end-to-end workflows with Kubeflow Pipelines
- 🤖 Deploy trained models for inference with KServe
- 🧠 Use Aitta for additional inference use cases

## 📖 Terms

| Term | Meaning |
|---|---|
| **LATU** | LUMI AI Training & Use, the LUMI AI Factory MLOps service this course is about: Kubeflow, MLflow, KServe and the `remote` runtime, set up to work together with LUMI and LUMI-O. |
| **LUMI-K** | The Kubernetes platform of LUMI that LATU runs on. |
| **Kubeflow project** | Your project in the Kubeflow Dashboard (`kf-...`), a Kubernetes namespace on LUMI-K. Each Kubeflow project has its own MLflow. |
| **LUMI project** | Your LUMI computing project (`project_<number>`). LUMI jobs use its billing units. |
| **Workspace** | Your JupyterLab in the Kubeflow Dashboard, where you run these notebooks. |
| **LUMI-O, bucket** | LUMI's S3-compatible object storage. Files are stored in buckets, which belong to the LUMI project. |
| **Secret** | A Kubernetes object in your Kubeflow project that stores keys and passwords, so they are not in your notebooks. |
| **FirecREST** | A web API to LUMI. LATU submits jobs to LUMI through it. |
| **Robot account** | A CSC account of the LUMI project that is not a person. Jobs that run as it need no personal 24-hour token. |
| **TrainJob** | A Kubeflow Trainer job. With the `remote` runtime, one TrainJob runs one Slurm job on LUMI. Its settings, such as the credential Secret, are annotations. |
| **Pod** | A running container in your Kubeflow project, such as your workspace or a TrainJob. |
| **`remote` runtime** | Our Kubeflow Trainer runtime that runs training jobs on LUMI: it submits them to Slurm via FirecREST. |
| **Credential Secret** | The FirecREST and LUMI-O keys a LUMI job runs with: the robot account's `lumi-robot` or your own `lumi-<you>`. |

## 🔧 Prerequisites

Get these before you start. You enter them in the setup notebooks.

| What | Who | Where | Entered in |
|---|---|---|---|
| A CSC user account: you log in to the Kubeflow Dashboard with it | every member | [my.csc.fi](https://my.csc.fi) | the Kubeflow Dashboard |
| A LUMI user account in a LUMI project with GPU billing units: the training jobs use the `small-g` partition | every member | [Getting started with LUMI](https://docs.lumi-supercomputer.eu/firststeps/getstarted/) | `00`, `01` |
| A LUMI-O key pair for the project's MLflow | one member, once per project | [auth.lumidata.eu](https://auth.lumidata.eu) | `00_Project_setup` |
| **Recommended:** a robot account's username and password | one member, once per project | [Ask CSC by email](https://docs.csc.fi/accounts/how-to-create-new-user-account/index.html#getting-a-machine-to-machine-robot-account); the password comes by SMS. FirecREST doesn't need the SSH keys that page mentions. | `00_Project_setup` |
| A LUMI-O key pair for the robot account | one member, once per project | [auth.lumidata.eu](https://auth.lumidata.eu) | `00_Project_setup` |
| Your own LUMI-O key pair | every member | [auth.lumidata.eu](https://auth.lumidata.eu) | `01_Credentials` |
| A personal FirecREST token, only to run jobs as yourself; valid for 24 hours | members without the robot account | [my.csc.fi](https://my.csc.fi/firecrest-token) | `01_Credentials` |
| An Aitta access token, only for section 300 | members who run it | [aitta.csc.fi](https://aitta.csc.fi) | section 300 |

**We strongly recommend the robot account.** LUMI jobs then run as the project's robot account and keep working without renewing a 24-hour token. Ask for it in time; until it arrives, run jobs with a personal FirecREST token.

LUMI-O keys belong to the LUMI project, so every key pair reaches all of its buckets. Separate key pairs let you renew or remove one without touching the others ([LUMI-O keys](https://docs.lumi-supercomputer.eu/storage/lumio/auth-lumidata-eu/)).

## 🚀 Ready to Start?

Once you have the required access, services, and credentials ready, you can set up your Kubeflow project.

### 1. Create a Kubeflow Project

Open the **[Kubeflow Dashboard](https://kf.apps.lumi-k.eu/)**, log in with your CSC user account and go to:

`Projects → + New Project`

Create a Kubeflow project for your work. The name of your project will automatically have prefix "kf-". This will create a namespace for you on LUMI-K.

### 2. Create a Workspace

Go to:

`Kubeflow Dashboard → Workspaces → Create workspace`

Choose the following in the steps of the form:

- **Workspace Kind:** JupyterLab Notebook
- **Image:** `jupyter-scipy:v1.11.1`, the default.
- **Pod Config:** large resources (4 CPU, 8 Gi). The default, small resources, has only 2 Gi of memory. Training runs on LUMI, so the workspace only needs memory for the data.
- **Properties:** give your workspace a name. Under **Home Volume**, choose **Attach New Volume** and set **Volume Size** to 20 Gi; a smaller volume is too small for the libraries.

Check your choices in **Summary** and click **Create**.

**Note!** Members of a Kubeflow project can open each other's workspaces, and code in a workspace has the same rights in the project as a member: it can, for example, read every member's credential Secret. Add to a project only people you trust with your LUMI keys.

### 3. Clone the Repository

Once the workspace is running, click **Connect** to open JupyterLab.

Open a new terminal and clone this repository:

```bash
git clone https://github.com/lumi-ai-factory/latu-mlops-tutorials.git
```

### 4. Run the Setup Notebooks

Run the setup notebooks:

1. `00_Project_setup.ipynb`: one project member runs this once per Kubeflow project. It sets up the project's MLflow keys, KServe and the recommended robot account (Secret `lumi-robot`).
2. `01_Credentials.ipynb`: every project member creates their own credential Secret `lumi-<you>`: their LUMI-O keys for notebooks and pipelines, and a FirecREST token if they run LUMI jobs as themselves instead of with `lumi-robot`.

You can also use `01_Credentials.ipynb` to update your FirecREST token when the 24-hour token expires.

### 5. Fire up your engines and get learning! 🚀

Go through the sections below in order, starting with `100_Notebook_ERA5-example`.

## 🗺️ Course Structure

The course has three sections. Go through them in order: 100 and 200 give you the tools to use LATU in your own work, and 300 adds a further example.

### 📓 100 — Notebook-based workflow

Start with the basics by building an end-to-end MLOps workflow step by step in Jupyter notebooks in your Kubeflow workspace.

You will fetch and preprocess ERA5 data, store it in LUMI-O, and run training on LUMI using FirecREST via the custom Kubeflow Trainer runtime `remote`.

### 🔄 200 — Kubeflow Pipelines

Turn the individual workflow steps into reproducible Kubeflow Pipelines.

The examples progress from a simple pipeline to a more advanced workflow with larger datasets, supervised learning, and KServe model deployment.

**Note!** KServe is included only as an example. The Kubeflow cluster has no GPUs, so KServe runs on CPUs, which limits it to small models.

### 🤖 300 — Aitta

Explore CSC's Aitta inference services and use them for different AI and ML use cases. You need an Aitta access token from [aitta.csc.fi](https://aitta.csc.fi).

### 🚧 Work in progress

These sections don't match the current setup yet. Skip them for now.

- **400 — DVC:** version and manage datasets with DVC, using LUMI-O as the storage backend.
- **500 — HEALTH example:** an MLOps workflow based on the HEALTH use case, with CSC's Containerized Workflows on LUMI.
- **600 — Advanced ERA5:** more advanced workflows built around the ERA5 dataset.

## 📜 Data and Licences

The code is licensed under MIT ([LICENSE](LICENSE)); the ERA5 data it uses is not. The tutorials download a subset of ERA5 hourly data on single levels for 2025 (`t2m`, `d2m`, `u10`, `v10`, as CSV) from the public LUMI-O bucket `era5-public` and modify it further. ERA5 is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). If you share the data or data derived from it, keep this attribution:

> Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.
>
> Copernicus Climate Change Service (2023): ERA5 hourly data on single levels from 1940 to present. Copernicus Climate Change Service (C3S) Climate Data Store (CDS). DOI: [10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47) (Accessed on or before 23-Apr-2026)
>
> Hersbach, H. et al. (2023): ERA5 hourly data on single levels from 1940 to present. Copernicus Climate Change Service (C3S) Climate Data Store (CDS), DOI: [10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47) (Accessed on or before 23-Apr-2026)
