from dataclasses import dataclass


@dataclass
class CONFIG:
    # Run
    run_name: str = "predictor_dataset_1.5b"
    seed: int = 42
    device: str = "0"
    out_path: str = "raw_data"
    # LLM
    model_name: str = "Qwen2.5-1.5B-Instruct-AWQ"
    default_model: str = "Qwen2.5-1.5B-Instruct-AWQ"
    model_path: str = "/Data/public"
    base_url: str = "http://localhost:8170/v1/completions"
    headers = {"Content-Type": "application/json"}
    num_avg: int = 3
    # Simulation
    interval: int = 1
    timeout: int = 60
    process_workers: int = 8
    thread_workers: int = 64
    poisson_lambda: float = 2  # How many times per second
    num_sample_per_dataset: int = 500
    num_times_datasets: int = 10
    evaluate: bool = True
    # Human Eval
    human_eval_timeout: float = 3.0
    human_eval_workers: int = 8
    # MMLU-Pro
    mmlu_pro_dataset_path: str = "dataset/MMLU-Pro"
    mmlu_pro_few_shots: int = 0
    mmlu_pro_max_prompt_length: int = 2048
    # GSM8K
    gsm8k_dataset_path: str = "dataset/GSM8K/gsm8k_test.parquet"
    gsm8k_few_shots: int = 0
    gsm8k_cot: bool = False
    # LiveCodeBench
    lcb_code_gen_dataset_path: str = "dataset/code_generation_lite"
    lcb_code_gen_workers: int = 4
    lcb_code_gen_timeout: int = 8
    # MATH-500
    math_500_dataset_path: str = "dataset/MATH-500"
