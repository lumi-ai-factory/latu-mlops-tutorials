# 🛠️ LUMI AI Factory: Introduction to LATU

This course introduces LATU (LUMI AI Training & Use), the MLOps service of LUMI AI Factory, and demonstrates how to build an end-to-end machine learning workflow using Kubeflow, LUMI, LUMI-O, MLflow, and KServe.

The best part? You get all these tools working together in one place, in a simple and practical way!

## 🎯 What You Will Learn

The course follows a practical heatwave detection example:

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
| **Kubeflow project** | Your project in the Kubeflow Dashboard (`kf-...`). Each Kubeflow project has its own MLflow. |
| **LUMI project** | Your LUMI computing project (`project_<number>`). LUMI jobs use its billing units. |
| **Workspace** | Your JupyterLab in the Kubeflow Dashboard, where you run these notebooks. |
| **`remote` runtime** | Our Kubeflow Trainer runtime that runs training jobs on LUMI: it submits them to Slurm via FirecREST. |
| **Credential Secret** | The FirecREST and LUMI-O keys a LUMI job runs with: the robot account's `lumi-robot` or your own `lumi-<you>`. |

## 🔧 Prerequisites

**We strongly recommend a robot account for LUMI access.** LUMI jobs then run as the LUMI project's robot account instead of with a personal token, and they keep working without renewing a 24-hour token.

Before starting the tutorials, make sure you have the following set up:

- **LUMI access**: A LUMI user account with access to a LUMI project.
- **LUMI-O**, LUMI's object storage, for your data, scripts and MLflow artifacts:
  - [Access tokens for LUMI-O](https://docs.lumi-supercomputer.eu/storage/lumio/auth-lumidata-eu/)
- **FirecREST**, which submits the jobs to LUMI:
  - **Robot account (recommended)**: [request a machine-to-machine robot account from CSC](https://docs.csc.fi/accounts/how-to-create-new-user-account/index.html#getting-a-machine-to-machine-robot-account) for your LUMI project. The FirecREST connection to LUMI needs both the robot account's **username and password**; CSC sends the password by SMS. The SSH keys mentioned on that page are not needed for FirecREST. One project member enters the username and password once in `00_Project_setup.ipynb`.
  - **Without a robot account**: a personal [access token for FirecREST](https://my.csc.fi/firecrest-token). Tokens are valid for 24 hours and must be renewed manually. This is suitable for individual use or for testing.
- **MLflow**: Each Kubeflow project has its own MLflow, available in the Kubeflow Dashboard under **MLflow**. It stores artifacts in LUMI-O with keys that one project member sets once in `00_Project_setup.ipynb`.

**Obtain and keep the required credentials for these services at hand.** You will enter them in the setup notebooks, `00_Project_setup.ipynb` (once per project) and `01_Credentials.ipynb`, where the environment is configured for the rest of the tutorials.

## 🚀 Ready to Start?

Once you have the required access, services, and credentials ready, you can set up your Kubeflow project.

### 1. Create a Kubeflow Project

Open the **[Kubeflow Dashboard](https://kf.apps.lumi-k.eu/)**, log in and go to:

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
