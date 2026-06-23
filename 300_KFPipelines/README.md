# ERA5 Kubeflow Pipelines

This repository contains multiple example Kubeflow pipelines demonstrating end-to-end workflows for processing ERA5 weather data and training machine learning models on the LUMI supercomputer.
To see more detailed explanation of the architecture of the pipelines, check `RATIONALE.md`

**Before running the pipelines!** Please note you have to use `30_LUMI-O_update-files.ipynb` notebook to push new Slurm-scripts into LUMI-O for pipelines 301 and 303!
Remember to update your variables and credentials into Slurm-scripts before pushing.

## 301 ERA5 Example Pipeline

This is a simple example Kubeflow pipeline that demonstrates how to fetch pre-processed ERA5 data, process it, push it to LUMI-O, and train a model with LUMI while tracking to external MLflow Tracking Server.

### Prerequisites

Before running this pipeline, ensure the following prerequisites are met:

1. **Completed Notebook Examples**: You must have run the notebook examples from the `100_Notebook_ERA5_example` directory to create and push the necessary SLURM script and training script to LUMI-O.

2. **Secrets Setup**: Set up the required secrets for:
   - LUMI-O (S3-compatible object storage)
   - FirecREST (for LUMI supercomputer access)

   Refer to the instructions in the README.md of the `200_Advanced_ERA5_example` directory for setting up these secrets.

3. **File Names and URIs**: Update the filenames and S3 URIs in the pipeline definition (at the bottom of `301_ERA5-example-pipeline.py`) to match the actual files you have in your LUMI-O bucket. The example assumes `slurm_script.sh` and `detect-heatwaves-training.py`, but adjust if your files have different names. Also update the S3 URI for both files.

### Pipeline Components

The pipeline consists of the following components:

#### 1. fetch_era5_data
- **Purpose**: Downloads ERA5 data from a provided URL
- **Data Source**: CSV file containing ERA5 data for January 2025
- **Output**: CSV file with raw ERA5 data

#### 2. process_data
- **Purpose**: Processes raw ERA5 data into daily aggregated features
- **Processing Steps**:
  - Convert temperatures from Kelvin to Celsius
  - Calculate relative humidity from temperature and dewpoint
  - Compute wind speed from u/v components
  - Group by latitude/longitude and resample to daily maximum values
- **Output**: CSV file with processed daily data

#### 3. push_to_lumi_o
- **Purpose**: Uploads processed data to LUMI-O object storage
- **Storage**: S3-compatible bucket for data persistence

#### 4. train_model
- **Purpose**: Submits and executes model training job on LUMI
- **Execution**: Uses Kubeflow's Custom Remote Trainer to submit SLURM job via FirecREST
- **Tracking**: Integrates with external MLflow server for experiment tracking

### How to Run the Pipeline

1. **Save the Pipeline**: Ensure the pipeline code is saved as `301_ERA5-example-pipeline.py`

2. **Compile to YAML**:
   ```bash
   python 301_ERA5-example-pipeline.py
   ```
   This generates `301_ERA5-example-pipeline.yaml`

3. **Upload to Kubeflow**: Upload the generated YAML file to your Kubeflow Pipelines UI and execute the pipeline

### Notes

- This example collects only a small subset of ERA5 data (January 2025) to keep the runtime short for demonstration purposes.
- This example uses Custom Trainer "remote" plugin developed by LUMI AI Factory to enable training jobs on LUMI instead of OpenShift.
- Ensure all required secrets are properly configured in your Kubeflow environment.
- The pipeline includes resource requests/limits optimized for the demo workflow.

## 302 ERA5 Advanced Example Pipeline

This pipeline demonstrates an end-to-end workflow for processing ERA5 weather data and training a machine learning model on the LUMI supercomputer. The pipeline fetches ERA5 data, processes it, stores it in LUMI-O object storage, transfers training scripts to LUMI, and executes model training with FirecREST while tracking experiments with MLflow.
The main takeaway from this pipeline compared to 301 is how to use FirecREST to push files and run training in LUMI instead of our remote trainer.

### Prerequisites

Before running this pipeline, ensure the following prerequisites are met:

1. **Completed Notebook Examples**: You must have run the notebook examples from the `100_Notebook_ERA5_example` directory to create and push the necessary SLURM script (`slurm_script.sh`) and training script (`detect-heatwaves-training.py`) to LUMI-O.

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
- **Purpose**: Downloads training scripts and SLURM scripts from LUMI-O
- **Files**: Retrieves `slurm_script.sh` and `detect-heatwaves-training.py`

#### 5. push_files_to_lumi
- **Purpose**: Transfers training script to LUMI supercomputer filesystem. Demonstrates the file transfer and access combatibilities of FirecREST
- **Method**: Uses FirecREST API for file upload
- **Permissions**: Sets executable permissions (760) on uploaded scripts

#### 6. train_model
- **Purpose**: Submits and executes model training job on LUMI
- **Execution**: Uses FirecREST to submit SLURM job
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
- The pipeline uses plain FirecREST for job submission instead of the Custom Remote Trainer, to demonstrate FirecREST capabilities.
- Ensure all required secrets are properly configured in your LUMI-K Kubeflow namespace.
- The pipeline includes resource requests/limits and caching options optimized for the demo workflow, if you change the dataset or training components, you might need to alter resource requests/limits.


## 303 ERA5 full example pipeline

Like previous pipelines this is training Autoencoder to detect heatwaves but instead of ending here, we would use this to create labelled dataset from the original for training even better supervised XGBoost -model. That model we will deploy into KServe for inference.

This example uses much bigger dataset to simulate real world usecase. It uses data for whole year 2025 to run first the unsupervised detection of the heatwaves and to create labelled dataset for next part. Second part of the pipeline takes that labelled dataset and runs supervised training to train (hopefully) even better model. Third part of the pipeline deploys the model from MLflow into KServe inference service to be used in applications.

Because the data is much bigger, we need to implement PVC to store it in pre-processing phase. That is because KFPipelines cannot handle well the transfer of big dataset between pipeline tasks.
Another detail worth noting is that for this we need to change the resource reservations for Slurm job by altering `slurm-script.sh`. We need to also define `client.wait_for_job_status(job_id, status={"Complete"}, timeout=7200)` longer timeout into `train_task` because the pipeline task will timeout after 10 min if the CustomTrainer hasn't completed by then.
We have also changed pipeline variables from "hard coded" variables into "user defined" ones which can be altered on pipeline run phase.
There are quite a few variables to fill for pipeline to complete.

You need to `oc apply -f yaml-components/kserve-components.yaml` in order pipeline to complete. If you have your supervised model already tracked into MLflow, you can add it's S3 url into `isvc.yaml` and apply that manually. Othervise applying just `kserve-components.yaml` is enough.
**Remember to modify relevant parts of the config before applying them!**

```
>ls 300_KFPipelines
.
├── yaml-components
│   ├── isvc.yaml # no need to apply for 303_Pipeline
│   ├── kserve-components.yaml # MUST BE applied for 303_Pipeline
```

Replace following lines in `slurm-script.sh` with following details

```
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --mem=48G
#SBATCH --partition=dev-g
```

After the changes, use notebook `102_ERA5_LUMI-O_operations.ipynb` to push it into LUMI-O your training-files directory
Edit `slurm_script_supervised.sh` from this directory to contain your credentials, filenames and paths.
Push `slurm_script_supervised.sh` and `supervised-heatwave-detector.py` into same bucket as other slurm script and training file.

To verify deployment of the model, you can enter the heatwave-app directory and deploy my mock application to manually feed weather data for model to detect. More instructions in `heatwave-app/README.md`

### How to Run the Pipeline

1. **Save the Pipeline**: Ensure the pipeline code is saved as `303_ERA5-full-example-pipeline.py`

2. **Compile to YAML**:
   ```bash
   python 303_ERA5-full-example-pipeline.py
   ```
   This generates `303_ERA5-advanced-example-pipeline.yaml`

3. **Upload to Kubeflow**: Upload the generated YAML file to your Kubeflow Pipelines UI
4. **Create Run**: Press +Create Run button, select Experiment **AND** check pipeline variables to match your filenames, URL's and OpenShift namespace your Kubeflow is running! 