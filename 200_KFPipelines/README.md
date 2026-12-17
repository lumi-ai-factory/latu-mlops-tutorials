# 🌍 ERA5 Kubeflow Pipelines

This folder contains two example Kubeflow pipelines, and a third one in progress, demonstrating end-to-end workflows for processing ERA5 weather data and training ML models on the LUMI supercomputer.
Why the example trains two models, an autoencoder and then XGBoost: `RATIONALE.md`.

**Data:** ERA5 from the Copernicus Climate Change Service, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution and citation: "📜 Data and Licences" in the [main README](../README.md).

## 🧩 Kubeflow Pipelines in short

A pipeline is a Python file that chains steps, called components. Each component runs in its own pod in your Kubeflow project and passes its output to the next one. You compile the file into a YAML file, upload it to the Kubeflow Dashboard and start a run. The run graph shows each step's state, logs and outputs, and you can run the pipeline again with other parameters.

Pipeline 201 does what notebooks 101–103 did, in four components:

| Component | Notebook |
|---|---|
| `fetch_era5_data` | 101: download the ERA5 file |
| `process_data` | 101: clean the data |
| `push_to_lumi_o` | 102: store the data in LUMI-O |
| `train_model` | 103: train on LUMI with the `remote` runtime |

**To run a compiled pipeline:** in JupyterLab, right-click the YAML file and choose **Download**. In the Kubeflow Dashboard, open **Pipelines**, click **Upload pipeline** and choose the file. Then click **Create run**, choose an experiment or create one, and start the run.

**If a step fails,** click it in the run graph and read its logs. If `train_model` fails, the reason is usually in the Slurm job's logs on LUMI: in a notebook, list your TrainJobs with `TrainerClient().list_jobs()` and fetch the logs with `lumi.fetch_slurm_logs(<TrainJob name>)`, as in notebook 103.

## 🚀 Getting Started

Before running the pipelines, make sure you have completed the following prerequisites.

Otherwise the pipelines are configured and ready to go.

### 🔧 Prerequisites

1. **Secrets Setup**:

    Complete `00_Project_setup.ipynb` and `01_Credentials.ipynb` to make sure the project and all access credentials have been configured.

2. **Upload scripts to LUMI-O**:

- `102_ERA5_LUMI-O_operations.ipynb` in `100_Notebook_ERA5-example` to create and push the necessary Slurm and training scripts to LUMI-O.
- `200_LUMI-O-update-files.ipynb` to push new Slurm scripts into LUMI-O for pipelines 201 and 202.

3. **Pipeline values**:

    Replace the placeholders in the pipeline definitions:
    - `train_bucket` and `data_bucket`: the names of your LUMI-O buckets.
    - `credentials`: `lumi-robot` to run the LUMI jobs as the project's robot account, or your own credential Secret `lumi-...` to run them with your FirecREST token.
    - `user`: your Kubeflow username. It names your folder on LUMI, the same as in the notebooks.

    Your credential Secret and username are printed in `01_Credentials.ipynb`. Other variables, like file names and S3 URIs, are already configured in the example and do not need to be changed.

4. **KFP Kubernetes extension**:

    The pipelines use `kfp.kubernetes`, which is a separate package. Install it once in your workspace terminal:

    ```bash
    pip install --user "kfp[kubernetes]==$(python3 -c 'import kfp; print(kfp.__version__)')"
    ```

---

## 📊 201 ERA5 Example Pipeline

A simple end-to-end example that:

- 🌡️ Fetches and processes ERA5 data
- 💾 Stores the processed data in LUMI-O
- 🚀 Runs model training on LUMI using the custom Trainer runtime `remote`
- 📈 Tracks the training with MLflow

### 🔄 Workflow

`ERA5 → Preprocessing → LUMI-O → Kubeflow Trainer → LUMI → MLflow`

### ▶️ Run the Pipeline

1. **Replace** the placeholders in the pipeline definition (Prerequisites 3).

2. **Compile** the pipeline:

   ```bash
   python 201_ERA5-example-pipeline.py
   ```
   to generate `201_ERA5-example-pipeline.yaml`

3. **Upload** the YAML file and create a run (see "To run a compiled pipeline" above). The run form shows `credentials` and `user` with the values you set, and you can still change them there.

4. **Observe** the progress in the run graph: each step turns green when it is done.

### 💡 Notes

- Uses a small ERA5 dataset from January 2025 for demonstration.
- **Takes** some minutes in Kubeflow, plus the LUMI job: at most 15 minutes once it starts, the time limit in its Slurm script, plus its time in the Slurm queue. The job uses one GPU on `small-g`.
- **Done** when all steps are green: MLflow has a new run in the experiment `era5_heatwave_example`, and your data bucket has `data.csv` and `labelled_data.csv`.

---

## 🤖 202 ERA5 Full Pipeline

An extended version of the previous ERA5 example that:

- 🌡️ Uses a larger ERA5 dataset covering the whole year 2025
- 🧠 Runs unsupervised training on LUMI to detect heatwave events
- 🏷️ Uses the detected events to create a labelled dataset
- 📈 Trains a supervised XGBoost heatwave detector
- 🔬 Tracks the training with MLflow
- 🚀 Deploys the trained model to KServe for inference

### 🔄 Workflow

`ERA5 → Preprocessing → LUMI-O → Kubeflow Trainer → LUMI → MLflow → KServe → Inference`

### ▶️ Run the Pipeline

1. **Replace** the placeholders in the pipeline definition (Prerequisites 3).

2. **Compile** the pipeline:

   ```bash
   python 202_ERA5-full-example-pipeline.py
   ```
   to generate `202_ERA5-full-example-pipeline.yaml`

3. **Upload** the YAML file and create a run (see "To run a compiled pipeline" above). The run form shows `credentials` and `user` with the values you set, and you can still change them there.

4. **Observe** the progress in the run graph: each step turns green when it is done.

5. **Test** inference with the model deployed on KServe in notebook `202_inference.ipynb`.

### 💡 Notes

- Uses the full year 2025 ERA5 dataset. It saves it in your data bucket as `data_full_year.csv`, and the labelled data
  as `labelled_data_full_year.csv`, so `data.csv` and `labelled_data.csv` of notebook 103 and pipeline 201 stay as they are.
- Training runs on LUMI through the `remote` runtime and FirecREST.
- Detects heatwaves with unsupervised training and creates labelled data for XGBoost.
- Deploys the supervised model from MLflow to KServe.
- Uses a PVC of its own for each run to pass the larger dataset between pipeline tasks. The run deletes it when the
  data is in LUMI-O, and again when the run ends, so a failed run does not leave it behind.
- Processes the 5.8 GB raw file in chunks, so every step fits in the memory limits of a Kubeflow project.
- **Takes** longer than 201: the 5.8 GB download and processing, then two LUMI jobs with Slurm time limits of 2 hours (unsupervised) and 15 minutes (supervised), plus their time in the Slurm queue. Each job uses one GPU on `small-g`.
- **Done** when all steps are green: MLflow has new runs in `era5_heatwave_example` and `era5_heatwave_example_supervised`, your data bucket has `data_full_year.csv` and `labelled_data_full_year.csv`, and the InferenceService `model` serves the model.

## 🚧 Work in progress: 203

`WIP_203_ERA5-advanced-example-pipeline.py` is not finished and doesn't match the current setup: skip it. It will show how to run the training on LUMI with plain FirecREST instead of the `remote` runtime.
