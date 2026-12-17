# 🌍 ERA5 Kubeflow Pipelines

This folder contains two example Kubeflow pipelines, and a third one in progress, demonstrating end-to-end workflows for processing ERA5 weather data and training ML models on the LUMI supercomputer.
For a more detailed explanation of the architecture of the pipelines, check `RATIONALE.md`.

**Data:** ERA5 from the Copernicus Climate Change Service, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution and citation: "📜 Data and Licences" in the [main README](../README.md).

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

3. **Upload** the generated YAML file to your Kubeflow Pipelines UI and create a run. The run form shows `credentials` and `user` with the values you set, and you can still change them there.

4. **Observe** the progress in KF Pipelines UI.

### 💡 Notes

- Uses a small ERA5 dataset from January 2025 for demonstration.
- Training is executed on LUMI through the `remote` runtime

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

3. **Upload** the generated YAML file to your Kubeflow Pipelines UI and create a run. The run form shows `credentials` and `user` with the values you set, and you can still change them there.

4. **Observe** the progress in KF Pipelines UI.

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
- Slurm resources and training timeout are increased for the larger workload.

# 🚧 WORK IN PROGRESS:

## 🔥 203 ERA5 Advanced Pipeline

This pipeline demonstrates an end-to-end workflow for processing ERA5 weather data and training a machine learning model on the LUMI supercomputer. The pipeline fetches ERA5 data, processes it, stores it in LUMI-O object storage, transfers training scripts to LUMI, and executes model training with FirecREST while tracking experiments with MLflow.
The main takeaway from this pipeline compared to 301 is how to use FirecREST to push files and run training in LUMI instead of the custom `remote` runtime.

### Prerequisites

Before running this pipeline, ensure the following prerequisites are met:

1. **Completed Notebook Examples**: You must have run the notebook examples from the `100_Notebook_ERA5_example` directory to create and push the necessary Slurm script (`slurm_script.sh`) and training script (`detect-heatwaves-training.py`) to LUMI-O.

2. **Secrets Setup**: Set up the required secrets for:
   - CDSAPI (for ERA5 data access)
   - LUMI-O (S3-compatible object storage)
   - FirecREST (for LUMI supercomputer access)

   Refer to the instructions in the README.md of the `200_Advanced_ERA5_example` directory for setting up these secrets.

3. **File Names**: Update the filenames in the pipeline definition (at the bottom of `302_ERA5-advanced-example-pipeline.py`) to match the actual files in your LUMI-O bucket. The example assumes `slurm_script.sh` and `detect-heatwaves-training.py`, but adjust if your files have different names.

### Pipeline Components

The pipeline consists of the following components:

#### 1. fetch_era5_data
- **Purpose**: Fetches ERA5 reanalysis data from the Copernicus Climate Data Store
- **Data Variables**: 2m temperature, 2m dewpoint temperature, 10m wind components (u, v)
- **Temporal Coverage**: First 15 days of July-October 2025 (subset for demo purposes)
- **Spatial Coverage**: Area bounded by [70°N, -10°E, 59°N, 32°E] - Northern Europe
- **Output**: NetCDF file with raw ERA5 data

#### 2. process_data
- **Purpose**: Processes raw ERA5 data into daily aggregated features
- **Processing Steps**:
  - Convert temperatures from Kelvin to Celsius
  - Calculate relative humidity from temperature and dewpoint
  - Compute wind speed from u/v components
  - Resample to daily maximum values
- **Output**: CSV file with processed daily data

#### 3. push_to_lumi_o
- **Purpose**: Uploads processed data to LUMI-O object storage
- **Storage**: S3-compatible bucket for data persistence

#### 4. pull_from_lumi_o
- **Purpose**: Downloads training scripts and Slurm scripts from LUMI-O
- **Files**: Retrieves `slurm_script.sh` and `detect-heatwaves-training.py`

#### 5. push_files_to_lumi
- **Purpose**: Transfers training script to LUMI supercomputer filesystem. Demonstrates the file transfer and access combatibilities of FirecREST
- **Method**: Uses FirecREST API for file upload
- **Permissions**: Sets executable permissions (760) on uploaded scripts

#### 6. train_model
- **Purpose**: Submits and executes model training job on LUMI
- **Execution**: Uses FirecREST to submit Slurm job
- **Tracking**: Integrates with external MLflow server for experiment tracking

### How to Run the Pipeline

1. **Save the Pipeline**: Ensure the pipeline code is saved as `302_ERA5-advanced-example-pipeline.py`

2. **Compile to YAML**:
   ```bash
   python 302_ERA5-advanced-example-pipeline.py
   ```
   This generates `302_ERA5-advanced-example-pipeline.yaml`

3. **Upload to Kubeflow**: Upload the generated YAML file to your Kubeflow Pipelines UI and execute the pipeline

### Notes

- This example uses a small subset of ERA5 data (first 15 days of July-October 2025) to keep runtime short for demonstration. Modify the `fetch_era5_data` component to collect more data as needed.
- If you want to try just FirecREST and not to create account for ECMWF, replace `fetch_era5_data` function from notebook 301 and use those raw data samples.
- The pipeline uses plain FirecREST for job submission instead of the custom `remote` runtime, to demonstrate FirecREST capabilities.
- Ensure all required secrets are properly configured in your LUMI-K Kubeflow namespace.
- The pipeline includes resource requests/limits and caching options optimized for the demo workflow, if you change the dataset or training components, you might need to alter resource requests/limits.