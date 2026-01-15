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
# Simulation
import requests
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from torch.utils.data import Dataset, DataLoader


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

    tokenizer = AutoTokenizer.from_pretrained(os.path.join(config.model_path, config.default_model))
    results = []
    with open("dataset/mixture_datasets.pkl", "rb") as f:
        mixed_data = pickle.load(f) * 50
        random.shuffle(mixed_data)

    class MixedDataset(Dataset):
        def __init__(self, mixed_data):
            self.data = mixed_data
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            return self.data[idx]

    dataset = MixedDataset(mixed_data)
    
    bsz = 12
    
    dataloader = DataLoader(
        dataset,
        batch_size=bsz,
        shuffle=True,
        collate_fn=lambda x: x
    )

    for i, batch_samples in enumerate(tqdm(dataloader, desc="Simulating")):
        batch_samples = copy.deepcopy(batch_samples)
        
        for s in batch_samples:
            s["batch_size"] = bsz
            s['prompt_len'] = 0
            s['response_len'] = 0
            s["request_start_time"] = time.time()
        
        batch_results = request(config, batch_samples, tokenizer)
        results.extend(batch_results)
    
    os.makedirs(os.path.join(config.out_path, config.run_name), exist_ok=True)
    
    results_df = pd.DataFrame(results)
    results_df.to_pickle(os.path.join(out_path, 'results.pkl'))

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
        
    #     results_df = pd.concat([mmlu_pro_df, lcb_code_gen_df, math_500_df], ignore_index=True).to_pickle(os.path.join(out_path, 'evaluated_results.pkl'))


if __name__ == "__main__":
    fire.Fire(main)
