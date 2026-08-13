#!/bin/bash
#SBATCH --account=project_xxxxxxx
#SBATCH --partition=standard-g
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=4:00:00
#SBATCH --gpus-per-node=8
#SBATCH --output=./log/output_%j.log
#SBATCH --error=./log/error_%j.log


module purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings

#LUMI-O IO credentials
export S3_ENDPOINT_URL="https://lumidata.eu"
export AWS_ACCESS_KEY_ID="<<<your_lumiO_access_key"
export AWS_SECRET_ACCESS_KEY="<<<your_lumiO_secrete_key>>>>"

#File paths
export SIF=/appl/local/laifs/containers/lumi-multitorch-u24r70f21m50t210-20260415_130625/lumi-multitorch-full-u24r70f21m50t210-20260415_130625.sif         #laifs-lumi-multi-latest.sif # tarkista onko tämä vai lumi-xxxxx

export HF_HOME=/scratch/${SLURM_JOB_ACCOUNT}/hf-cache/hub
mkdir -p $HF_HOME

export HF_TOKEN_PATH=~/.cache/huggingface/token

OUTPUT_DIR=/scratch/${SLURM_JOB_ACCOUNT}/health_demo_data/ft_model
mkdir -p $OUTPUT_DIR

MODEL_NAME="google/medgemma-1.5-4b-it"

#MLFLOW_MLRUNS_DIR=$OUTPUT_DIR/mlruns
#mkdir -p $MLFLOW_MLRUNS_DIR

#MLFLOW_EXPERIMENT="${MODEL_NAME##*/}structured-note-finetuned"

#MLflow tracking credentials
MLFLOW_TRACKING_URI="<<<your_credentials>>>>"
export MLFLOW_TRACKING_USERNAME="<<<<your-user>>>>"
export MLFLOW_TRACKING_PASSWORD="<<<your_password>>>>"
MLFLOW_EXPERIMENT_NAME="Health_demo_finetuned"

# NOTE!!! Use the same json file name you used when submitting the data_mod_vllm job
JSON_FILE=/scratch/${SLURM_JOB_ACCOUNT}/health_demo_data/augmented_data.json

export TOKENIZERS_PARALLELISM=false

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT="1${SLURM_JOB_ID:0-4}" # set port based on SLURM_JOB_ID to avoid conflicts

export SINGULARITYENV_PREPEND_PATH=/user-software/bin # gives access to packages inside the container

set -xv

echo "Job started at $(date)"
echo "Running on node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"

srun singularity exec $SIF python -m torch.distributed.run \
    --nnodes=$SLURM_JOB_NUM_NODES \
    --nproc_per_node=$SLURM_GPUS_PER_NODE \
    --node_rank $SLURM_PROCID \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    finetune_train.py $* \
    --input-model "$MODEL_NAME" \
    --output-path $OUTPUT_DIR \
    --mlflow_tracking_uri $MLFLOW_TRACKING_URI \
    --mlflow_experiment $MLFLOW_EXPERIMENT_NAME \
    --json-file $JSON_FILE \
    --model_output_name="${MODEL_NAME##*/}-structured_note_${SLURM_JOB_ID}" \
    --num-workers $SLURM_CPUS_PER_TASK \
    --batch_size=8 \
    --peft \
    # --max-steps=400 \
