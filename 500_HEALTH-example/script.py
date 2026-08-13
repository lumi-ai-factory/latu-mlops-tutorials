#!/usr/bin/env python3

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv() -> bool:
        return False

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable):
        return iterable

import argparse
import asyncio
import os
import sys
import re
import glob
import json
import yaml

os.environ["VLLM_CONFIGURE_LOGGING"] = "0"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_USE_TRITON_FLASH_ATTN"] = "0"
os.environ["VLLM_USE_V1"] = "0"

try:
    from vllm.sampling_params import SamplingParams
    from vllm import LLM
except ImportError:
    SamplingParams = None
    LLM = None

try:
    from openai import AsyncOpenAI
except ImportError:
    AsyncOpenAI = None

load_dotenv()


def fail(message: str) -> None:
    """Print the failure message and exit the program."""
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(1)


def load_task_spec(task_file: str) -> dict:
    """Load and return the task specification from a YAML file."""
    try:
        with open(task_file, "r") as file:
            return yaml.safe_load(file)
    except Exception as e:
        fail(f"Failed to load task specification: {e}")


def initialize_llm(model_path: str, num_gpus: int):
    """Initialize and return the LLM model."""
    if LLM is None or SamplingParams is None:
        fail("vLLM is not installed in this environment")

    try:
        return LLM(
            model=model_path,
            tensor_parallel_size=num_gpus,
            gpu_memory_utilization=0.94,
            max_num_seqs=200,
            limit_mm_per_prompt={"image": 1},
            max_num_batched_tokens=4096,
            enable_chunked_prefill=True,
            distributed_executor_backend="mp",
        )
    except Exception as e:
        fail(f"Failed to initialize LLM: {e}")


def resolve_path(path_value: str, base_dir: str) -> str:
    """Resolve a path relative to the task file directory when needed."""
    if not path_value:
        return path_value
    if os.path.isabs(path_value):
        return path_value
    return os.path.normpath(os.path.join(base_dir, path_value))


def prepare_tasks(task_spec: dict, task_file: str) -> list:
    """Prepare tasks from the task specification by reading input files."""
    task_dir = os.path.dirname(os.path.abspath(task_file))

    input_pattern = resolve_path(task_spec["inputs"], task_dir)
    input_regexp = input_pattern.replace("{*}", "(.*?)")
    input_files = sorted(glob.glob(input_pattern.replace("{*}", "*")))
    instructions_file = resolve_path(task_spec["instructions"], task_dir)
    output_template = resolve_path(task_spec.get("outputs", ""), task_dir)

    try:
        with open(instructions_file, "r") as f:
            instructions_content = f.read()
    except Exception as e:
        fail(f"Failed to read instructions file {instructions_file}: {e}")

    tasks = []

    for input_file in input_files:
        match = re.search(input_regexp, input_file)
        if not match:
            fail(f"Name match failed for file: {input_file}")

        wildcard_part = match.group(1)
        output_file = output_template.replace("{}", wildcard_part)
        output_file = output_file.replace("{*}", wildcard_part)

        output_dir = os.path.dirname(output_file)

        os.makedirs(output_dir, exist_ok=True)

        if not os.access(output_dir, os.W_OK):
            fail(f"Output directory {output_dir} is not writable")

        if not os.access(input_file, os.R_OK):
            fail(f"Input file {input_file} is not readable")

        try:
            with open(input_file, "r") as f:
                input_content = json.load(f)
        except Exception as e:
            fail(f"Failed to read input file {input_file}: {e}")

        if isinstance(input_content, dict):
            input_text = json.dumps(input_content)
        else:
            input_text = str(input_content)

        prompt = instructions_content.replace("{input}", input_text)
        tasks.append({
            "prompt": prompt,
            "output_file": output_file,
            "input_file": input_file,
            "response": None,
        })

    return tasks


def save_responses(tasks: list) -> None:
    """Save the responses to the respective output files."""
    for task in tasks:
        try:
            with open(task["output_file"], "w", encoding="utf-8") as file:
                file.write(task["response"] or "")
        except Exception as e:
            fail(f"Failed to write response to file {task['output_file']}: {e}")


def process_tasks_local(tasks: list, llm) -> None:
    """Process tasks using a locally loaded vLLM model."""
    requests = [[{"role": "user", "content": task["prompt"]}] for task in tasks]
    sampling_params = SamplingParams(max_tokens=50000)

    try:
        outputs = llm.chat(requests, sampling_params=sampling_params, use_tqdm=True)
        for index, task in enumerate(tasks):
            task["response"] = outputs[index].outputs[0].text
    except Exception as e:
        fail(f"Failed to process tasks locally: {e}")


async def process_tasks_remote(tasks: list, client: AsyncOpenAI, model_name: str) -> None:
    """Process tasks using an OpenAI-compatible vLLM server endpoint."""
    async def process_one(task):
        try:
            response = await client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": task["prompt"]}],
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            print(f"Error processing task {task['input_file']}: {exc}", file=sys.stderr)
            return ""

    try:
        results = await asyncio.gather(*(process_one(task) for task in tasks))
        for task, result in zip(tasks, results):
            task["response"] = result
    except Exception as e:
        fail(f"Failed to process tasks remotely: {e}")


def resolve_task_file_and_model(task_file_arg, model_arg):
    """Resolve the task file path and model name from CLI arguments."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_task_file = os.path.join(script_dir, "task.yaml")

    if task_file_arg:
        if os.path.isfile(task_file_arg):
            return task_file_arg, model_arg
        if model_arg is None:
            return default_task_file, task_file_arg
        fail(f"Task file '{task_file_arg}' does not exist")

    return default_task_file, model_arg


def main(task_file: str, batch_size: int, model_name: str, backend: str = None, api_url: str = None,
         json_name: str = None, input_bucket: str = None) -> None:
    """Main processing loop."""
    task_spec = load_task_spec(task_file)
    print(f"Task Specification: {task_spec}")

    tasks = prepare_tasks(task_spec, task_file)
    print(f"Prepared {len(tasks)} tasks")

    resolved_model = model_name or task_spec.get("model")
    if not resolved_model:
        fail("Model must be provided via --model or task specification")

    if backend == "vllm" and api_url:
        if AsyncOpenAI is None:
            fail("openai package is not installed")
        client = AsyncOpenAI(base_url=api_url, api_key="EMPTY")
        for start in tqdm(range(0, len(tasks), batch_size)):
            batch = tasks[start:start + batch_size]
            asyncio.run(process_tasks_remote(batch, client, resolved_model))
            save_responses(batch)
    else:
        models_dir = "/appl/local/laifs/models"
        if os.path.exists(resolved_model):
            model_path = resolved_model
        else:
            model_path = f"{models_dir}/{resolved_model}"

        num_gpus = int(os.environ.get("SLURM_GPUS_ON_NODE", 1))
        llm = initialize_llm(model_path, num_gpus)

        for start in tqdm(range(0, len(tasks), batch_size)):
            batch = tasks[start:start + batch_size]
            process_tasks_local(batch, llm)
            save_responses(batch)

    if json_name:
        payload = {
            "model": resolved_model,
            "backend": backend,
            "input_bucket": input_bucket,
            "tasks": [task["output_file"] for task in tasks],
        }
        with open(json_name, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    print(f"Processed {len(tasks)} tasks successfully")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process tasks using local or remote vLLM with task specification")
    parser.add_argument("task_file", nargs="?", default=None, help="Path to the task specification YAML file")
    parser.add_argument("--tasks", dest="tasks_file", type=str, default=None, help="Path to the task specification YAML file")
    parser.add_argument("--model", type=str, default=None, help="Model name or path to use for LLM inference")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for processing tasks")
    parser.add_argument("--backend", type=str, default=None, help="Whether to use LLM hosted by own vLLM server")
    parser.add_argument("--api-url", type=str, default=None, help="API URL for the vLLM backend")
    parser.add_argument("--json_name", type=str, default=None, help="Optional JSON file for saving a summary")
    parser.add_argument("--input-bucket", type=str, default=None, help="Optional input bucket name")
    args, _ = parser.parse_known_args()

    task_file_arg = args.tasks_file or args.task_file
    resolved_task_file, resolved_model = resolve_task_file_and_model(task_file_arg, args.model)
    main(
        resolved_task_file,
        batch_size=args.batch_size,
        model_name=resolved_model,
        backend=args.backend,
        api_url=args.api_url,
        json_name=args.json_name,
        input_bucket=args.input_bucket,
    )
