# Health-example

## WIP warning!

> 🚧 **Work in progress:** this section doesn't match the current LATU setup yet. Skip it for now.

This directory contains a work-in-progress Kubeflow pipeline for the [Health example](https://github.com/henrimerilainen-csc/health_case/tree/main) by Henri Meriläinen. `old-health-pipeline.py` is an obsolete first attempt with hard-coded parallelism and hand-written Slurm and training scripts for each shard. It doesn't run as is and is kept for reference.

## Health-pipeline with Containerized Worfklows
**WIP!** 

`602_CWF-HEALTH-pipeline`

This pipeline demonstrates to use Kubeflow pipeline for real world case to develop the AI model to transcript discussion with Doctor and patient to create structured note about the discussion. 
It uses the concept of [Containerized Workflows](https://docs.lumi-supercomputer.eu/laif/software/workflows/) to run user defined parallelism in LUMI to augment [dataset](hf://datasets/AGBonnet/augmented-clinical-notes/augmented_notes_30K.jsonl) which is used to fine-tune [Medgemma model](google/medgemma-1.5-4b-it) for the task. NOTE! You have to have HuggingFace token set up for Medgemma!

Progress status: User can set the instruction-file path, and task specs in Pipeline initialialization. The parallelism is done with Kubeflow `parallelFor` and user-defined amount of parallel [CWF tasks](https://github.com/lumi-ai-factory/laifs-cwf-workflows/tree/master/vllm-text-processing) are launched in LUMI with our **custom remote trainer**. The slurm-scipt template and training script are WIP, so things might not work as I've planned. 
The "fan-out" phase to collect sharded data into one augmented dataset for fine-tuning is not tested. So it might not work. 
The fine-tuning phase is not yet adjusted to use [Containerized workflows](https://github.com/lumi-ai-factory/laifs-cwf-workflows/tree/master/llm-finetuning-single-node-full-sft). 

Please use Notebook `601_CWF_HealthNotebook.ipynb` to set everything up for pipeline before compiling and running it.

## Tasks
- [ ] Rename batch.sh to batch_template.sh and reflect into all places.
- [ ] Test and fix FanIn (augment_task) to properly augment data from sharded jsons (currently it does empty "structured_notes" column instead of appending corresponding json content from output-directory)
- [ ] Implement CWF concept for Finetune phase
- [ ] Go through whole pipeline to check and fix all the oddities!