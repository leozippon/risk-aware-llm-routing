# Reference: https://github.com/declare-lab/instruct-eval/blob/main/human_eval/main.py#L35
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter
from tqdm import tqdm
import numpy as np
import pandas as pd
from human_eval.data import HUMAN_EVAL, read_problems, stream_jsonl, write_jsonl
from human_eval.execution import check_correctness


def filter_code(completion: str) -> str:
    pattern = r"```python(.*?)```"
    matches = re.search(pattern, completion, re.DOTALL)
    if not matches:
        matches = re.search(r"```(.*?)```", completion, re.DOTALL)
        if not matches:
            return ""
    code_block = matches.group(1).strip()
    # code_block = re.sub(r"^\s*python\s*", "", code_block, flags=re.IGNORECASE)
    return code_block


def fix_indents(text: str) -> str:
    return text.replace("\t", "    ")


def make_human_eval_message(code: str) -> list[dict]:
    return [{  
        "role": "user",  
        "content": f"""
        You are a Python code generation expert. Please return executable code blocks wrapped in triple backticks with the language label (e.g., ```python).

        Example:
        Input: Implement quicksort
        Output: ```python
        def quick_sort(arr):
            if len(arr) <= 1:
                return arr
            pivot = arr[len(arr) // 2]
            # Partition logic...
        ```

        Current task: {code}
        """
    }]


def load_humaneval_data() -> list[dict]:
    # Read data
    raw_text = read_problems()
    data = []
    for id in tqdm(range(len(raw_text)), desc="Loading HumanEval Dataset"):
        data.append({
            "task": "human_eval",
            "id": id,
            "category": "code",
            "raw_text": raw_text[f'HumanEval/{id}']["prompt"].replace("    ", "\t"),
            "ground_truth": raw_text[f'HumanEval/{id}']["canonical_solution"]
        })
    return data


def evaluate_human_eval(
    human_eval_df: pd.DataFrame,
    n_workers: int = 4,
    timeout: float = 3.0,
    problem_file: str = HUMAN_EVAL
):
    """
    Evaluates the functional correctness of generated samples, and writes
    results to f"{sample_file}_results.jsonl.gz"
    """

    problems = read_problems(problem_file)

    # Check the generated samples against test suites.
    with ThreadPoolExecutor(max_workers=n_workers) as executor:

        futures = []
        completion_id = 0
        results = []

        for index, sample in human_eval_df.iterrows():
            sample = dict(sample)
            task_id = "HumanEval/" + str(sample["id"])
            completion = filter_code(fix_indents(sample["response"]))
            args = (problems[task_id], completion, timeout, completion_id)
            future = executor.submit(check_correctness, *args)
            futures.append(future)
            completion_id += 1

        for future in as_completed(futures):
            result = future.result()
            tmp = dict(human_eval_df.iloc[result["completion_id"]])
            tmp["is_correct"] = result["passed"]
            results.append(tmp)

    human_eval_df = pd.DataFrame(results)
    return human_eval_df

def evaluate_human_eval_(**kwargs):
    # Params
    config = kwargs.pop("config", None)
    model_name = kwargs.pop("model_name", None)
    model = kwargs.pop("model", None)
    tokenizer = kwargs.pop("tokenizer", None)
    sampling_params = kwargs.pop("sampling_params", None)
    out_path = os.path.join(config.out_path, "human_eval", config.run_name, model_name)
    os.makedirs(out_path, exist_ok=True)
    num_samples_per_task = config.num_samples_per_task
    if "3B" in model_name:
        num_samples_per_batch = config.large_batch
    elif "7B" in model_name:
        num_samples_per_batch = config.mid_batch
    else:
        num_samples_per_batch = config.small_batch
    n_workers = config.n_workers
    timeout = config.timeout
    # Human Eval
    problem_file: str = HUMAN_EVAL
    # Read data
    raw_text = read_problems()
    raw_x = []
    task_ids = []
    for ids in raw_text:
        task_ids.append(ids)
        raw_x.append(raw_text[ids]["prompt"].replace("    ", "\t"))
    accs = []
    times = []

    # Evaluate
    for i in tqdm(range(len(raw_x)), desc="Evaluating Human-Eval"):
        preds = []
        run_times = []
        task_id = task_ids[i]
        for j in range(num_samples_per_task//num_samples_per_batch):
            pred = []
            run_time = []
            messages = code_to_messages(raw_x[i], num_samples_per_batch)
            prompts = chat_template(messages, model, tokenizer)

            start = perf_counter()
            outputs = model.generate(
                prompts,
                sampling_params=sampling_params,
                use_tqdm=False,
                lora_request=None,
            )
            elapsed = (perf_counter() - start) * 1000

            run_time.append(elapsed)
            batch_completions = [filter_code(fix_indents(output.outputs[0].text)) for output in outputs]
            for sample in batch_completions:
                result = dict(
                    task_id=task_id,
                    completion=sample,
                )
                pred.append(result)
            preds.extend(pred)
            run_times.append(run_time)
        run_times = np.mean(run_times)
        sample_file = os.path.join(out_path, f"completion_{i}.jsonl")
        write_jsonl(sample_file, preds)
        acc = evaluate_accuracy(sample_file, n_workers, timeout, problem_file, ignore_incomplete=True)
        times.append(run_times)
        accs.append(acc)

    pd.DataFrame({
        "raw_x": raw_x,
        "accuracy": accs,
        "inference_time": times,
        }).to_csv(os.path.join(out_path, 'statics.csv'))