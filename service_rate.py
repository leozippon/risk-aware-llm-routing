# Other
import os
# import json
import fire
import random
import copy
import numpy as np
import pandas as pd
from tqdm import tqdm
# LLM
from transformers import AutoTokenizer
# Utils
from configs import CONFIG
from utils import update_config, make_message
# HumanEval
# from humaneval import load_humaneval_data, make_human_eval_message, evaluate_human_eval
# MMLU-Pro
from mmlu_pro import load_mmlu_pro_data, evaluate_mmlu_pro
# LiveCodeBench
from live_code_bench import load_lcb_code_gen_data, evaluate_lcb_code_gen
# MATH-500
from math_500 import load_math_500_data, evaluate_math_500
# GSM8K
# from gsm8k import load_gsm8k_data, make_gsm8k_message, evaluate_gsm8k
# Simulation
import requests
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
import time


def schedule(samples, config):
    schedule_start_time = time.time()
    schedule_end_time = time.time()
    for sample in samples:
        sample["model_name"] = os.path.join(config.model_path, config.default_model)  # TODO
        sample["schedule_start_time"] = schedule_start_time
        sample["schedule_end_time"] = schedule_end_time
    return samples


def chat(config, sample, tokenizer):
    try:
        message = make_message(sample["raw_text"], tokenizer)
        payload = {
            "model": os.path.join(config.model_path, config.default_model),
            "prompt": message,
            "max_tokens": 10240,  # Transformer Default Set to 20, extend length;
        }
        response = requests.post(config.base_url, json=payload, headers=config.headers, timeout=config.timeout)
        result = response.json()
        request_end_time = time.time()
        prefill_duration = float(response.headers['X-Prefill-Duration'])
        decode_duration = request_end_time - sample["schedule_end_time"] - prefill_duration
        return {
            "task": sample["task"],
            "id": sample["id"],
            "category": sample["category"],
            "raw_text": sample["raw_text"],
            "ground_truth": sample["ground_truth"],
            "model": sample["model_name"].split("/")[-1],
            "is_complete": True,
            "request": message,
            "response": result.get("choices", [{}])[0].get("text"),
            "request_start_time": sample["request_start_time"],
            "schedule_start_time": sample["schedule_start_time"],
            "schedule_end_time": sample["schedule_end_time"],
            "request_complete_time": request_end_time,
            "prefill_duration": prefill_duration,
            "decode_duration": decode_duration,
            "batch_size": sample["batch_size"],
            'prompt_len': sample['prompt_len'],
            'response_len': sample['response_len']
        }
    except Exception as e:
        print(f"Error processing {sample['task']}, {sample['id']}: {str(e)}")
        request_end_time = time.time()
        return {
            "task": sample["task"],
            "id": sample["id"],
            "category": sample["category"],
            "raw_text": sample["raw_text"],
            "ground_truth": sample["ground_truth"],
            "model": sample["model_name"].split("/")[-1],
            "is_complete": False,
            "request": message,
            "response": "",
            "request_start_time": sample["request_start_time"],
            "schedule_start_time": sample["schedule_start_time"],
            "schedule_end_time": sample["schedule_end_time"],
            "request_complete_time": request_end_time,
            "prefill_duration": 0,
            "decode_duration": 0,
            "batch_size": sample["batch_size"],
            'prompt_len': sample['prompt_len'],
            'response_len': sample['response_len'],
        }
    

def request(config, batch_samples, tokenizer):
    # Initiate Client
    futures = []
    batch_results = []
    batch_samples = schedule(batch_samples, config)
    with ThreadPoolExecutor(max_workers=config.thread_workers) as executor:
        for sample in batch_samples:
            future = executor.submit(chat, config, sample, tokenizer)
            futures.append(future)
        for future in as_completed(futures):
            result = future.result()
            batch_results.append(result)
        
    return batch_results


def main(**kwargs):
    # Load Config
    config = CONFIG()
    update_config((config), **kwargs)
    print(config)
    # Set Env
    random.seed(config.seed)
    np.random.seed(config.seed)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ["CUDA_VISIBLE_DEVICES"] = config.device
    out_path = os.path.join(config.out_path, config.run_name)

    # Load data
    # human_eval_data = load_humaneval_data()
    # mmlu_pro_data = load_mmlu_pro_data(config)
    # lcb_code_gen_data = load_lcb_code_gen_data(config)
    # math_500_data = load_math_500_data(config)
    
    # gsm8k_data = load_gsm8k_data(config)
    
    # mixed_data = random.sample(mmlu_pro_data, config.num_sample_per_dataset) \
    #     + random.sample(lcb_code_gen_data, config.num_sample_per_dataset) \
    #         + random.sample(math_500_data, config.num_sample_per_dataset)
    # mixed_data = mixed_data.copy() * config.num_times_datasets
    # random.shuffle(mixed_data)


    # with open("dataset/mixed_data.pkl", "rb") as f:
    #     mixed_data = pickle.load(f)
    # dataset_len = len(mixed_data)

    tokenizer = AutoTokenizer.from_pretrained(os.path.join(config.model_path, config.default_model))
# with ThreadPoolExecutor(max_workers=config.process_workers) as executor:
    futures = []
    results = []
    window_start_time = time.time()

    # duration_over_bsz = pd.read_pickle('raw_data/prefill_duration/duration_over_bsz.pkl')
    
    # mixed_data = [mixed_data[i] for i, l in enumerate(num_tokens) if (l > 280) & (l < 320)]
    with open("dataset/decode_data_1.5b.pkl", "rb") as f:
        mixed_data = pickle.load(f).to_dict('records')
    # mixed_data = [d for d in mixed_data if (d['response_len'] < 420) & (d['response_len'] > 380)]
    max_tokens = 16384
    for i, sample in enumerate(tqdm(mixed_data[:32], desc="Simulating")):
        """ 用来筛选Data用来测Prefill """
        # TODO: Sampling process may cause variant
        # max_data = [d for d in mixed_data if (d['prompt_len'] > 80+i*10) & (d['prompt_len'] < 100+i*10)]
       

        """ 用来筛选Data用来测Decode """
        max_data = []
        for p in range(17):   
            data = [d for d in mixed_data if (d['response_len_mean'] > 185+i*10) & (d['response_len_mean'] < 215+i*10)]
            data = [d for d in data if (d['prompt_len'] > 80+p*10) & (d['prompt_len'] < 100+p*10)]
            if len(data) > len(max_data):
                max_data = data
        
        current_time = time.time()
        for bsz in range(1,33):
            for k in range(1,51):  # 重复50次
                # batch_samples = random.sample(sampled_data, bsz)
                # batch_samples = random.sample(mixed_data, bsz)
                batch_samples = copy.deepcopy(random.sample(max_data, bsz))
                for s in batch_samples:
                    s["batch_size"] = bsz  # TODO: Debug
                    s['prompt_len'] = 0
                    s['response_len'] = 200 + i * 10
                    s["request_start_time"] = time.time()
            # if current_time - window_start_time >= config.interval or i == dataset_len - 1:
                # args = (config, batch_samples, tokenizer)
                # future = executor.submit(request, *args)
                # futures.append(future)
                # batch_samples = []
                # window_star_time = current_time
                batch_results = request(config, batch_samples, tokenizer)
                # if k % 2 == 0:
                #     time.sleep(10)
                # else:
                #     time.sleep((0.02466 * bsz + 0.01008) + (3.53935+0.08752*bsz)/2)
        # time.sleep(random.expovariate(config.poisson_lambda))

    # for future in as_completed(futures):
    #     batch_results = future.result()
                results.extend(batch_results)
    
    os.makedirs(os.path.join(config.out_path, config.run_name), exist_ok=True)
    
    results_df = pd.DataFrame(results)
    results_df.to_pickle(os.path.join(out_path, 'results.pkl'))

    # Human_eval
    # human_eval_df = evaluate_human_eval(
    #     results_df[results_df["task"]=="human_eval"],
    #     config.human_eval_workers,
    #     config.human_eval_timeout
    #     )
    # if config.evaluate:
    #     mmlu_pro_df = evaluate_mmlu_pro(
    #         results_df[results_df["task"]=="mmlu_pro"]
    #     )
    #     lcb_code_gen_df = evaluate_lcb_code_gen(
    #         results_df[results_df["task"]=="lcb_code_gen"],
    #         config
    #     )
    #     math_500_df = evaluate_math_500(
    #         results_df[results_df["task"]=="math_500"]
    #     )
    #     # gsm8k_df = evaluate_gsm8k(
    #     #     results_df[results_df["task"]=="gsm8k"]
    #     # )

    #     results_df = pd.concat([mmlu_pro_df, lcb_code_gen_df, math_500_df], ignore_index=True).to_pickle(os.path.join(out_path, 'evaluated_results.pkl'))
    


if __name__ == "__main__":
    fire.Fire(main)
