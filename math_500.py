# Reference: https://github.com/huggingface/Math-Verify/tree/main
from datasets import load_dataset
from tqdm import tqdm
from configs import CONFIG


import argparse
import pandas as pd
from typing import Any
from math_verify.metric import math_metric
from math_verify.parser import LatexExtractionConfig, ExprExtractionConfig
import sympy


def serialize_sympy_object(obj: Any) -> str:
    """Convert sympy object to string representation."""
    if obj is None:
        return ""
    try:
        if isinstance(obj, (list, tuple)):
            return ", ".join(str(x) if x is not None else "" for x in obj)
        return str(obj)
    except Exception as e:
        return f"Error: {str(e)}"


def compare_answers(extracted: Any, gold: Any) -> bool:
    """Compare extracted answer with gold answer."""
    if extracted is None or gold is None:
        return False
    try:
        # Handle lists/tuples of expressions
        if isinstance(extracted, (list, tuple)) and isinstance(gold, (list, tuple)):
            if len(extracted) != len(gold):
                return False
            return all(sympy.simplify(a - b) == 0 for a, b in zip(extracted, gold))
        
        # Handle single expressions
        return sympy.simplify(extracted - gold) == 0
    except Exception:
        # If comparison fails (e.g. different types), return False
        return False


def evaluate_math_500(df: pd.DataFrame, gold_is_latex: bool = True) -> pd.DataFrame:
    """Process each answer through the sympy extraction workflow and compare with gold using math_verify."""
    results = []
    df = df.copy()
    
    # Create the verification function
    verify_func = math_metric(
        gold_extraction_target=(LatexExtractionConfig() if gold_is_latex else ExprExtractionConfig(),),
        pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
        aggregation_function=max,
        precision=6
    )
    
    is_correct = []

    for _, row in tqdm(df.iterrows(), desc="Evalutaing MATH-500"):
        extracted_answers = None
        gold_answers = None
        grade = 0
        try:
            # Use the verification function
            grade, extracted_answers = verify_func([row['ground_truth']], [row['response']])
            
            if extracted_answers is None:
                extracted_answers = None
                gold_answers = None
            else:
                gold_answers = extracted_answers[0]
                extracted_answers = extracted_answers[1]

            if grade == 1:
                is_correct.append(True)
            else:
                is_correct.append(False)
            
            result = {
                'original_answer': row['ground_truth'],
                'gold_answer': row['response'],
                'extracted_answer': extracted_answers,
                'extracted_gold': gold_answers,
                'is_correct': grade == 1
            }
            
            results.append(result)
            
        except Exception as e:
            results.append({
                'original_answer': row['ground_truth'],
                'gold_answer': row['response'],
                'extracted_answer': extracted_answers,
                'extracted_gold': gold_answers,
                'is_correct': grade == 1,
                'error': str(e)
            })
            is_correct.append(grade == 1)
    df["is_correct"] = is_correct
    
    return df


def load_math_500_data(config):
    dataset = load_dataset(config.math_500_dataset_path, split='test')
    data = []
    for id, sample in enumerate(tqdm(dataset, desc="Loading MATH-500 Dataset")):

        data.append({
            "task": "math_500",
            "id": sample["unique_id"],
            "category": sample["subject"],
            "raw_text": sample["problem"] + " Please put your final answer within \boxed{}.",
            "ground_truth": sample["solution"],
        })

    return data


# Debug
# if __name__ == "__main__":
#     import json
#     with open("raw_data/dynamic_sampling/raw_results.json", 'r', encoding='utf-8') as f:
#         results = json.load(f)
    
#     results_df = pd.DataFrame(results)
#     evaluate_math_500(results_df)
