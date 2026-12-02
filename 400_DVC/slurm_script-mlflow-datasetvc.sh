#!/bin/bash
#SBATCH --job-name=kf-era5-example
#SBATCH --account=project_xxxxx
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --mem=48G
#SBATCH --partition=small-g
#SBATCH --output=output-kf-era5-example.o%j
#SBATCH --error=error-kf-era5-example.e%j

module purge
module use /appl/local/csc/modulefiles/
module load pytorch

#MLflow tracking credentials
export MLFLOW_TRACKING_URI="<ADD YOUR MLFLOW URI> "
export MLFLOW_TRACKING_USERNAME="<ADD YOUR MLFLOW USERNAME>"
export MLFLOW_TRACKING_PASSWORD="<ADD YOUR MLFLOW PASSWORD>"
export MLFLOW_EXPERIMENT_NAME="era5_heatwave_dataVC"

#LUMI-O IO credentials
export S3_ENDPOINT_URL="https://lumidata.eu"
export AWS_ACCESS_KEY_ID="<ADD YOUR ACCESS KEY>"
export AWS_SECRET_ACCESS_KEY="<ADD YOUR SECRET ACCESS KEY>"

echo "==== REMOTE JOB START ===="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_SUBMIT_DIR: $SLURM_SUBMIT_DIR"

echo "Running python script in LUMI compute node..."

srun python3 ./detect-heatwaves-training-mlflow-datasetvc.py \
  --input-bucket <your DATA files bucket name> \
  --input-key data.csv \
  --output-key labelled_data.csv \
  --local-input <path to your DATA directory>/pipeline_data/data.csv \
  --local-output <path to your DATA directory>/labelled_data.csv \
  --epochs 20 \
  --batch-size 256

EXIT_CODE=$?

echo "Script exit code: $EXIT_CODE"
echo "==== REMOTE JOB END ===="

exit $EXIT_CODE