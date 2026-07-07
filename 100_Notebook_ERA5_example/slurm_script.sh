#!/bin/bash
#SBATCH --job-name=kf-era5-example
#SBATCH --account=project_462001101
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --mem=8G
#SBATCH --partition=dev-g
#SBATCH --output=firecrest-%j.out
#SBATCH --error=firecrest-%j.err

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

python3 ./script.py.py \
  --input-bucket erika-data-files \
  --input-key data.csv \
  --output-key labelled_data.csv \
  --local-input ./data.csv \
  --local-output ./labelled_data.csv \
  --epochs 50 \
  --batch-size 256

EXIT_CODE=$?

echo "Script exit code: $EXIT_CODE"
echo "==== REMOTE JOB END ===="

exit $EXIT_CODE
