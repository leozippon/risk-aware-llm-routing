# Reference: https://github.com/TIGER-AI-Lab/MMLU-Pro
import os
import re
import transformers
from datasets import load_dataset
import pandas as pd
from tqdm import tqdm

choices = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P"]


def preprocess(test_df):
    res_df = []
    for each in test_df:
        options = []
        for opt in each["options"]:
            if opt == "N/A":
                continue
            options.append(opt)
        each["options"] = options
        res_df.append(each)
    return res_df


def select_by_category(df, subject):
    res = []
    for each in df:
        if each["category"] == subject:
            res.append(each)
    return res


def format_cot_example(example, including_answer=True):
    prompt = "Question:\n"
    question = example["question"]
    options = example["options"]
    prompt += question + "\n"
    prompt += "Options:\n"
    for i, opt in enumerate(options):
        prompt += "{}. {}\n".format(choices[i], opt)
    if including_answer:
        cot_content = example["cot_content"].replace("A: Let's think step by step.",
                                                     "Answer: Let's think step by step.")
        prompt += cot_content + "\n\n"
    else:
        prompt += "Answer: Let's think step by step."
    return prompt


def generate_cot_prompt(val_df, curr, k, config):
    prompt = ""
    with open(os.path.join(config.mmlu_pro_dataset_path, "cot_prompt_lib/initial_prompt.txt"), "r") as fi:
        for line in fi.readlines():
            prompt += line
    subject = curr["category"]
    val_df = select_by_category(val_df, subject)
    val_df = val_df[: k]
    prompt = prompt.replace("{$}", subject) + "\n"
    for example in val_df:
        prompt += format_cot_example(example, including_answer=True)
    prompt += format_cot_example(curr, including_answer=False)
    return prompt


def load_mmlu_pro_data(config):

    tokenizer = transformers.AutoTokenizer.from_pretrained(os.path.join(config.model_path, config.default_model), trust_remote_code=True)
    
    data = load_dataset(config.mmlu_pro_dataset_path)
    full_test_df, full_val_df = data["test"], data["validation"]
    full_test_df = preprocess(full_test_df)
    full_val_df = preprocess(full_val_df)

    selected_subjects = []

    for each in full_test_df:
        if each["category"] not in selected_subjects:
            selected_subjects.append(each["category"])

    selected_subjects = sorted(selected_subjects)

    data = []

    for subject in tqdm(selected_subjects, desc="Loading MMLU-Pro Dataset"):
        test_df = select_by_category(full_test_df, subject)
        val_df = select_by_category(full_val_df, subject)
        for i in range(len(test_df)):
            k = config.mmlu_pro_few_shots
            curr = test_df[i]
            prompt_length_ok = False
            prompt = None
            while not prompt_length_ok:
                prompt = generate_cot_prompt(val_df, curr, k, config)
                inputs = tokenizer(prompt, return_tensors="pt")
                inputs = {key: value.cuda() for key, value in inputs.items()}
                length = len(inputs["input_ids"][0])
                if length < config.mmlu_pro_max_prompt_length:
                    prompt_length_ok = True
                k -= 1
            data.append({
                "task": "mmlu_pro",
                "id": curr["question_id"],
                "category": subject,
                "raw_text": prompt,
                "ground_truth": curr["answer"]
            })
    
    return data


def extract_answer(text):
    pattern = r"answer is \(?([A-J])\)?"
    match = re.search(pattern, text)
    if match:
        return match.group(1)
    else:
        return extract_again(text)


def extract_again(text):
    match = re.search(r'.*[aA]nswer:\s*([A-J])', text)
    if match:
        return match.group(1)
    else:
        return extract_final(text)
    

def extract_final(text):
    pattern = r"\b[A-J]\b(?!.*\b[A-J]\b)"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(0)
    else:
        return None
    

def evaluate_mmlu_pro(df: pd.DataFrame):
    results = []

    for index, sample in tqdm(df.iterrows(), desc="Evaluting MMLU-Pro"):
        pred = extract_answer(sample["response"])
        tmp = dict(sample)
        if pred == sample["ground_truth"]:
            tmp["is_correct"] = True
        else:
            tmp["is_correct"] = False
        results.append(tmp)
    df = pd.DataFrame(results)
    return df
