#!/bin/bash
#SBATCH --job-name=kf-era5-example
#SBATCH --account=project_xxxxx
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --mem=48G
#SBATCH --partition=dev-g
#SBATCH --output=output-kf-era5-step1-unsupervised.o%j
#SBATCH --error=error-kf-era5-step1-unsupervised.e%j

module purge
module use /appl/local/csc/modulefiles/
module load pytorch

#MLflow tracking credentials
export MLFLOW_TRACKING_URI="<ADD YOUR MLFLOW URI> "
export MLFLOW_TRACKING_USERNAME="<ADD YOUR MLFLOW USERNAME>"
export MLFLOW_TRACKING_PASSWORD="<ADD YOUR MLFLOW PASSWORD>"
export MLFLOW_EXPERIMENT_NAME="STEP1_era5_heatwave_unsupervised"

#LUMI-O IO credentials
export S3_ENDPOINT_URL="https://lumidata.eu"
export AWS_ACCESS_KEY_ID="<ADD YOUR ACCESS KEY>"
export AWS_SECRET_ACCESS_KEY="<ADD YOUR SECRET ACCESS KEY>"

echo "==== REMOTE JOB START ===="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_SUBMIT_DIR: $SLURM_SUBMIT_DIR"

echo "Running python script in LUMI compute node..."

srun python3 ./detect-heatwaves-training.py \
  --input-bucket data-files \
  --input-key data.csv \
  --output-key labelled_data.csv \
  --local-input /scratch/${SLURM_JOB_ACCOUNT}/pipeline_data/data.csv \
  --local-output /scratch/${SLURM_JOB_ACCOUNT}/pipeline_data/labelled_data.csv \
  --epochs 50 \
  --batch-size 256

EXIT_CODE=$?

echo "Script exit code: $EXIT_CODE"
echo "==== REMOTE JOB END ===="

exit $EXIT_CODE