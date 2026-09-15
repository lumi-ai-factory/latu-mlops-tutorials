#!/bin/bash
#SBATCH --job-name=kf-era5-example
#SBATCH --account=project_462001101 # Change this
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --mem=8G
#SBATCH --partition=dev-g
#SBATCH --output=output-kf-era5-step2-supervised.o%j
#SBATCH --error=error-kf-era5-step2-supervised.e%j

module purge
module use /appl/local/csc/modulefiles/
module load pytorch

# Set variables
set -e 
source .env

echo "==== REMOTE JOB START ===="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_SUBMIT_DIR: $SLURM_SUBMIT_DIR"

echo "Running python script in LUMI compute node..."

srun python3 ./supervised-heatwave-detector.py \
  --input-bucket data-files \
  --input-key labelled_data.csv \
  --local-input /scratch/${SLURM_JOB_ACCOUNT}/pipeline_data/data.csv

EXIT_CODE=$?

echo "Script exit code: $EXIT_CODE"
echo "==== REMOTE JOB END ===="

exit $EXIT_CODE