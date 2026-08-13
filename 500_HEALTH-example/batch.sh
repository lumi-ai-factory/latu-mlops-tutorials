#!/bin/bash
#SBATCH --account=project_XXXXXXXX
#SBATCH --partition=small-g
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --gpus-per-node=2
#SBATCH --mem=120G
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --output=./output_%j.log
#SBATCH --error=./error_%j.log

# BASE_DIR will be mounted into the container at LAIFS_APPL_DIR

export CONTAINER=/appl/local/laifs/containers/lumi-multitorch-latest.sif
#WORKFLOW=/appl/local/laifs/workflows/vllm-text-processing/vllm-process-simple.py

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TMPDIR=$(mktemp -d)

module --force purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings

## Juha in
# For Kubeflow FanOut
DATADIR={{DATA_PATH}}
PROCESS_NUMBER={{PROCESS_NUMBER}}
PIPELINE_FILE_DIR=/scratch/${SLURM_JOB_ACCOUNT}/pipeline_files

# Health task specifics
WORKFLOW=./script.py
export HF_HUB_CACHE=/scratch/${SLURM_JOB_ACCOUNT}/hf-cache/hub/
export HIP_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES

VLLM_LOG=$PWD/vllm.log
#mkdir -p $(dirname $VLLM_LOG)

MODEL="openai/gpt-oss-120b"
JSON_NAME="data.json"
BATCH_SIZE=256

# Start up the vLLM server
singularity exec $CONTAINER vllm serve $MODEL \
--tensor-parallel-size 2 \
--chat-template-content-format openai \
--load-format runai_streamer \
--port 8000 > $VLLM_LOG &

VLLM_PID=$!

cleanup() {
    echo "Cleaning up vLLM process $VLLM_PID"
    kill $VLLM_PID 2>/dev/null || true
}
trap cleanup EXIT

echo "Starting vLLM process $VLLM_PID - logs go to $VLLM_LOG"

# Wait until vLLM is running
sleep 20
while ! curl http://0.0.0.0:8000 >/dev/null 2>&1
do
    if [ -z "$(ps --pid $VLLM_PID --no-headers)" ]; then
        echo "vLLM crashed"
        exit 1
    fi
    sleep 10
done

# Run the actual Python job
singularity exec $CONTAINER bash -c "
    export CUDA_VISIBLE_DEVICES='' && \
    python3 $WORKFLOW \
        --backend vllm \
        --batch_size $BATCH_SIZE \
        --model $MODEL \
        --api-url http://0.0.0.0:8000/v1 \
        --json_name $JSON_NAME \
        --input-bucket health-pipeline-processed-$PROCESS_NUMBER \
        --tasks $PIPELINE_FILE_DIR/task_$PROCESS_NUMBER.yaml
"

#srun singularity run --env MAP_HIP_TO_ROCR_VISIBLE_DEVICES=1 --env TORCH_COMPILE_DISABLE=1 $CONTAINER python3 $WORKFLOW $PIPELINE_FILE_DIR/task_0$PROCESS_NUMBER.yaml

Q_EXIT_CODE=$?

# Return the same exit code as data_mod.py
exit $Q_EXIT_CODE

kill $VLLM_PID
## Juha out

#srun singularity run --env MAP_HIP_TO_ROCR_VISIBLE_DEVICES=1 --env TORCH_COMPILE_DISABLE=1 $CONTAINER $WORKFLOW ./task.yaml