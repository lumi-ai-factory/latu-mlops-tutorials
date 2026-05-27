#!/bin/bash
#SBATCH --job-name=kf-era5-example
#SBATCH --account=project_xxxxxxx
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --mem=8G
#SBATCH --partition=dev-g
#SBATCH --output=output-kf-era5-supervised-example.o%j
#SBATCH --error=error-kf-era5-supervised-example.e%j

module purge
module use /appl/local/csc/modulefiles/
module load pytorch

#MLflow tracking credentials
export MLFLOW_TRACKING_URI="<ADD YOUR MLFLOW URI> "
export MLFLOW_TRACKING_USERNAME="<ADD YOUR MLFLOW USERNAME>"
export MLFLOW_TRACKING_PASSWORD="<ADD YOUR MLFLOW PASSWORD>"
export MLFLOW_EXPERIMENT_NAME="era5_heatwave_supervised"

#LUMI-O IO credentials
export S3_ENDPOINT_URL="https://lumidata.eu"
export AWS_ACCESS_KEY_ID="<ADD YOUR ACCESS KEY>"
export AWS_SECRET_ACCESS_KEY="<ADD YOUR SECRET ACCESS KEY>"

echo "==== REMOTE JOB START ===="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_SUBMIT_DIR: $SLURM_SUBMIT_DIR"

echo "Running python script in LUMI compute node..."

srun <path to your TRAINING SCRIPT directory>/supervised-heatwave-detector.py \
  --input-bucket era5 \
  --input-key labelled_data.csv \
  --local-input <path to your DATA directory>/data.csv

EXIT_CODE=$?

echo "Script exit code: $EXIT_CODE"
echo "==== REMOTE JOB END ===="

exit $EXIT_CODE