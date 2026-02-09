# Other
import os
# import json
import fire
import random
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

    out_path = 'raw_data/predictor_dataset_3b'

    results_df = pd.read_pickle(os.path.join(out_path, 'results.pkl'))

    results_df = results_df[results_df['is_complete']==True]

    mmlu_pro_df = evaluate_mmlu_pro(
        results_df[results_df["task"]=="mmlu_pro"]
    )
    lcb_code_gen_df = evaluate_lcb_code_gen(
        results_df[results_df["task"]=="lcb_code_gen"],
        config
    )
    math_500_df = evaluate_math_500(
        results_df[results_df["task"]=="math_500"]
    )

    results_df = pd.concat([mmlu_pro_df, lcb_code_gen_df, math_500_df], ignore_index=True).to_pickle(os.path.join(out_path, 'evaluated_results.pkl'))
    

if __name__ == "__main__":
    fire.Fire(main)
