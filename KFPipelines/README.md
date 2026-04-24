# 02 ERA5 Advanced Example Pipeline

This repository contains an example Kubeflow pipeline that demonstrates an end-to-end workflow for processing ERA5 weather data and training a machine learning model on the LUMI supercomputer. The pipeline fetches ERA5 data, processes it, stores it in LUMI-O object storage, transfers training scripts to LUMI, and executes model training while tracking experiments with MLflow.

## Prerequisites

Before running this pipeline, ensure the following prerequisites are met:

1. **Completed Notebook Examples**: You must have run the notebook examples from the `100_Notebook_ERA5_example` directory to create and push the necessary SLURM script (`slurm_script.sh`) and training script (`detect-heatwaves-training.py`) to LUMI-O.

2. **Secrets Setup**: Set up the required secrets for:
   - CDSAPI (for ERA5 data access)
   - LUMI-O (S3-compatible object storage)
   - FirecREST (for LUMI supercomputer access)
   - MLflow (for experiment tracking)

   Refer to the instructions in the README.md of the `200_Advanced_ERA5_example` directory for setting up these secrets.

3. **File Names**: Update the filenames in the pipeline definition (at the bottom of `02_ERA5-advanced-example-pipeline.py`) to match the actual files in your LUMI-O bucket. The example assumes `slurm_script.sh` and `detect-heatwaves-training.py`, but adjust if your files have different names.

## Pipeline Components

The pipeline consists of the following components:

### 1. fetch_era5_data
- **Purpose**: Fetches ERA5 reanalysis data from the Copernicus Climate Data Store
- **Data Variables**: 2m temperature, 2m dewpoint temperature, 10m wind components (u, v)
- **Temporal Coverage**: First 15 days of July-October 2025 (subset for demo purposes)
- **Spatial Coverage**: Area bounded by [70°N, -10°E, 59°N, 32°E] - Northern Europe
- **Output**: NetCDF file with raw ERA5 data

### 2. process_data
- **Purpose**: Processes raw ERA5 data into daily aggregated features
- **Processing Steps**:
  - Convert temperatures from Kelvin to Celsius
  - Calculate relative humidity from temperature and dewpoint
  - Compute wind speed from u/v components
  - Resample to daily maximum values
- **Output**: CSV file with processed daily data

### 3. push_to_lumi_o
- **Purpose**: Uploads processed data to LUMI-O object storage
- **Storage**: S3-compatible bucket for data persistence

### 4. pull_from_lumi_o
- **Purpose**: Downloads training scripts and SLURM scripts from LUMI-O
- **Files**: Retrieves `slurm_script.sh` and `detect-heatwaves-training.py`

### 5. push_files_to_lumi
- **Purpose**: Transfers training script to LUMI supercomputer filesystem. Demonstrates the file transfer and access combatibilities of FirecREST
- **Method**: Uses FirecREST API for file upload
- **Permissions**: Sets executable permissions (760) on uploaded scripts

### 6. train_model
- **Purpose**: Submits and executes model training job on LUMI
- **Execution**: Uses FirecREST to submit SLURM job
- **Tracking**: Integrates with external MLflow server for experiment tracking

## How to Run the Pipeline

1. **Save the Pipeline**: Ensure the pipeline code is saved as `02_ERA5-advanced-example-pipeline.py`

2. **Compile to YAML**:
   ```bash
   python 02_ERA5-advanced-example-pipeline.py
   ```
   This generates `02_ERA5-advanced-example-pipeline.yaml`

3. **Upload to Kubeflow**: Upload the generated YAML file to your Kubeflow Pipelines UI and execute the pipeline

## Notes

- This example uses a small subset of ERA5 data (first 15 days of July-October 2025) to keep runtime short for demonstration. Modify the `fetch_era5_data` component to collect more data as needed.
- The pipeline uses plain FirecREST for job submission instead of the Custom Remote Trainer, to demonstrate FirecREST capabilities.
- Ensure all required secrets are properly configured in your LUMI-K Kubeflow namespace.
- The pipeline includes resource requests/limits and caching options optimized for the demo workflow, if you change the dataset or training components, you might need to alter resource requests/limits.