"""
预测器训练脚本 - 优化版本
用于训练用户请求特征预测模型，供 IQN 强化学习环境使用。

优化点：
1. TF-IDF: 增加 max_features, 使用 sublinear_tf, 优化 ngram_range
2. ML 模型: 优化各模型超参数
3. LLM 微调: 调整 learning_rate, batch_size, warmup 等
4. 代码结构: 配置类统一管理, 模块化设计
"""

import os
import time
import json
import pickle
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import warnings
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple

from torch.utils.data import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score

# ML 模型
from sklearn.linear_model import Ridge, Lasso, ElasticNet, RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments,
    EarlyStoppingCallback,
    logging
)

# ==========================================
# 配置类
# ==========================================

@dataclass
class TrainConfig:
    """统一配置管理"""
    # GPU 设置
    cuda_device: str = "1"
    
    # 数据路径
    data_dir: str = "/Data/lzp/routing/src/dataset/predictor_data"
    train_file: str = "train_set.pkl"
    valid_file: str = "valid_set.pkl"
    test_file: str = "test_set.pkl"
    
    # 输出目录
    results_dir: str = "./results_multi"
    ml_models_dir: str = "./ml_models_save"
    
    # TF-IDF 配置 (优化后)
    tfidf_max_features: int = 10000  # 进一步增加特征数
    tfidf_ngram_range: Tuple[int, int] = (1, 3)  # 扩展到 trigram
    tfidf_sublinear_tf: bool = True  # 使用对数 TF 缩放
    tfidf_min_df: int = 2  # 最小文档频率
    tfidf_max_df: float = 0.95  # 最大文档频率
    
    # ML 模型超参数 (优化后)
    # Ridge: 使用 RidgeCV 自动选择最佳 alpha
    ridge_alphas: List[float] = field(default_factory=lambda: [0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0])
    ridge_alpha: float = 0.5  # 备选固定 alpha
    lasso_alpha: float = 0.005  # 降低正则化
    knn_neighbors: int = 8  # 减少邻居数
    knn_weights: str = "distance"  # 使用距离加权
    svr_c: float = 2.0  # 增加 C 值
    svr_epsilon: float = 0.05  # 减小 epsilon
    rf_n_estimators: int = 200  # 增加树的数量
    rf_max_depth: int = 15  # 限制深度防止过拟合
    rf_min_samples_split: int = 5
    rf_max_features: str = "sqrt"
    gb_n_estimators: int = 150
    gb_learning_rate: float = 0.08
    gb_max_depth: int = 6
    gb_subsample: float = 0.8
    xgb_n_estimators: int = 200
    xgb_learning_rate: float = 0.08
    xgb_max_depth: int = 6
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8
    xgb_reg_alpha: float = 0.1
    xgb_reg_lambda: float = 1.0
    
    # LLM 微调配置 (针对 deberta-v3-base 优化)
    llm_epochs: int = 30  # 增加 epochs 以充分训练
    llm_train_batch_size: int = 8  # 适中的 batch size
    llm_eval_batch_size: int = 32
    llm_learning_rate: float = 2e-5  # 使用较小学习率更稳定
    llm_weight_decay: float = 0.01  # 适度权重衰减
    llm_warmup_ratio: float = 0.1  # warmup
    llm_max_length: int = 256  # 增加最大长度以捕获更多文本信息
    llm_patience: int = 5  # 增加 early stopping patience
    llm_gradient_accumulation_steps: int = 4  # 增加梯度累积，等效更大 batch
    llm_label_smoothing: float = 0.0  # 回归任务不使用 label smoothing
    
    # DeBERTa 专用配置
    deberta_learning_rate: float = 1.5e-5  # DeBERTa 使用更小的学习率
    deberta_epochs: int = 35  # DeBERTa 训练更多轮
    deberta_max_length: int = 320  # DeBERTa 使用更长的序列
    deberta_warmup_ratio: float = 0.15
    deberta_weight_decay: float = 0.02
    
    # 速度测试配置
    speed_batch_sizes: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64])
    speed_test_runs: int = 5  # 多次测试取平均
    speed_warmup_runs: int = 3  # 预热次数
    
    # 基础指标
    base_metrics: List[str] = field(default_factory=lambda: [
        "log_response_len_mean", "log_response_len_std", "accuracy"
    ])
    
    # 模型路径
    model_paths: Dict[str, str] = field(default_factory=lambda: {
        "flan-t5-small": "/Data/public/flan-t5-small",
        "deberta-v3-base": "/Data/public/deberta-v3-base",
        "Qwen2.5-0.5B": "/Data/public/Qwen2.5-0.5B"
    })
    
    # 随机种子
    seed: int = 1
    
    # 是否使用多进程 (稳定性考虑设为 1)
    n_jobs: int = 1

# 全局配置实例
CONFIG = TrainConfig()

# ==========================================
# 环境初始化
# ==========================================

def setup_environment(config: TrainConfig):
    """初始化环境设置"""
    # GPU 设置
    os.environ["CUDA_VISIBLE_DEVICES"] = config.cuda_device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using Device: {device}")
    
    # 禁用并行警告
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    warnings.filterwarnings("ignore")
    logging.set_verbosity_error()
    
    # 设置随机种子
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    
    # 创建输出目录
    os.makedirs(config.results_dir, exist_ok=True)
    os.makedirs(config.ml_models_dir, exist_ok=True)
    
    return device

# ==========================================
# 数据处理模块
# ==========================================

def load_and_pivot_data(path: str, base_metrics: List[str]) -> Tuple[List[str], np.ndarray, List[str]]:
    """
    读取数据并将其转换为宽格式（Pivot）。
    
    Args:
        path: 数据文件路径
        base_metrics: 基础指标列表
    
    Returns:
        X_raw: 原始文本列表
        Y_values: 目标值矩阵
        target_names: 目标列名称
    """
    try:
        df = pd.read_pickle(path)
    except Exception as e:
        print(f"[ERROR] Failed to read {path}: {e}")
        return [], np.array([]), []

    # 透视表转换
    df_pivot = df.pivot_table(
        index='raw_text', 
        columns='model', 
        values=base_metrics, 
        aggfunc='first'
    )
    
    # 重命名列
    df_pivot.columns = [f"{col[1]}_{col[0]}" for col in df_pivot.columns]
    df_pivot = df_pivot.reindex(sorted(df_pivot.columns), axis=1)
    
    # 处理缺失值
    if df_pivot.isnull().values.any():
        print(f"[WARN] NaN found in pivot table for {path}, filling with column means.")
        df_pivot = df_pivot.fillna(df_pivot.mean())

    X_raw = df_pivot.index.tolist()
    Y_values = df_pivot.values
    target_names = df_pivot.columns.tolist()
    
    return X_raw, Y_values, target_names


def load_all_data(config: TrainConfig) -> Tuple:
    """加载所有数据集"""
    print("\n" + "="*60)
    print("[STEP] Loading and Pivoting Datasets...")
    print("="*60)
    
    data_paths = {
        "train": os.path.join(config.data_dir, config.train_file),
        "valid": os.path.join(config.data_dir, config.valid_file),
        "test": os.path.join(config.data_dir, config.test_file)
    }
    
    X_train, Y_train, target_cols = load_and_pivot_data(
        data_paths["train"], config.base_metrics
    )
    X_valid, Y_valid, valid_cols = load_and_pivot_data(
        data_paths["valid"], config.base_metrics
    )
    X_test, Y_test, test_cols = load_and_pivot_data(
        data_paths["test"], config.base_metrics
    )
    
    # 验证数据一致性
    assert target_cols == valid_cols, "Train and Valid target columns do not match!"
    assert target_cols == test_cols, "Train and Test target columns do not match!"
    
    num_labels = Y_train.shape[1]
    print(f"[INFO] Train samples: {len(X_train)}, Valid: {len(X_valid)}, Test: {len(X_test)}")
    print(f"[INFO] Number of output targets (Models × Metrics): {num_labels}")
    
    return (X_train, Y_train, X_valid, Y_valid, X_test, Y_test, target_cols, num_labels)


def scale_targets(Y_train: np.ndarray, Y_valid: np.ndarray, Y_test: np.ndarray) -> Tuple:
    """标准化目标变量"""
    print("\n[STEP] Scaling Targets (StandardScaler)...")
    scaler = StandardScaler()
    Y_train_scaled = scaler.fit_transform(Y_train)
    Y_valid_scaled = scaler.transform(Y_valid)
    Y_test_scaled = scaler.transform(Y_test)
    return scaler, Y_train_scaled, Y_valid_scaled, Y_test_scaled

# ==========================================
# 评估模块
# ==========================================

def evaluate_predictions(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    model_name: str, 
    col_names: List[str]
) -> Dict[str, float]:
    """
    统一评估预测结果。
    
    Args:
        y_true: 真实值
        y_pred: 预测值
        model_name: 模型名称
        col_names: 列名称列表
    
    Returns:
        包含各类指标的字典
    """
    # 处理 NaN
    if np.isnan(y_pred).any():
        y_pred = np.nan_to_num(y_pred)
    
    metrics = {
        "MSE_Avg": mean_squared_error(y_true, y_pred),
        "MAE_Avg": mean_absolute_error(y_true, y_pred),
        "R2_Avg": r2_score(y_true, y_pred)
    }
    
    try:
        r2_raw = r2_score(y_true, y_pred, multioutput='raw_values')
        mse_raw = mean_squared_error(y_true, y_pred, multioutput='raw_values')
        for i, col in enumerate(col_names):
            metrics[f"R2_{col}"] = r2_raw[i]
            metrics[f"MSE_{col}"] = mse_raw[i]
    except Exception as e:
        print(f"[WARN] Could not compute raw_values metrics for {model_name}: {e}")
    
    return metrics

# ==========================================
# ML 模型训练模块
# ==========================================

def create_tfidf_vectorizer(config: TrainConfig) -> TfidfVectorizer:
    """创建优化的 TF-IDF 向量化器"""
    return TfidfVectorizer(
        max_features=config.tfidf_max_features,
        ngram_range=config.tfidf_ngram_range,
        sublinear_tf=config.tfidf_sublinear_tf,  # 使用 1 + log(tf) 替代 tf
        min_df=config.tfidf_min_df,
        max_df=config.tfidf_max_df,
        stop_words='english',
        lowercase=True,
        strip_accents='unicode'
    )


def create_ml_models(config: TrainConfig) -> Dict[str, Any]:
    """创建优化后的 ML 模型字典"""
    return {
        # 使用 RidgeCV 自动选择最佳 alpha
        "TFIDF+Ridge": RidgeCV(
            alphas=config.ridge_alphas,
            cv=5,  # 5 折交叉验证
            scoring='neg_mean_squared_error'
        ),
        "TFIDF+Lasso": Lasso(
            alpha=config.lasso_alpha,
            max_iter=2000
        ),
        "TFIDF+KNN": KNeighborsRegressor(
            n_neighbors=config.knn_neighbors,
            weights=config.knn_weights,
            metric='cosine',  # 使用余弦相似度
            n_jobs=config.n_jobs
        ),
        "TFIDF+SVR": SVR(
            C=config.svr_c,
            epsilon=config.svr_epsilon,
            kernel='rbf'
        ),
        "TFIDF+RandomForest": RandomForestRegressor(
            n_estimators=config.rf_n_estimators,
            max_depth=config.rf_max_depth,
            min_samples_split=config.rf_min_samples_split,
            max_features=config.rf_max_features,
            n_jobs=config.n_jobs,
            random_state=config.seed
        ),
        "TFIDF+GradBoosting": GradientBoostingRegressor(
            n_estimators=config.gb_n_estimators,
            learning_rate=config.gb_learning_rate,
            max_depth=config.gb_max_depth,
            subsample=config.gb_subsample,
            random_state=config.seed
        ),
        "TFIDF+XGBoost": XGBRegressor(
            n_estimators=config.xgb_n_estimators,
            learning_rate=config.xgb_learning_rate,
            max_depth=config.xgb_max_depth,
            subsample=config.xgb_subsample,
            colsample_bytree=config.xgb_colsample_bytree,
            reg_alpha=config.xgb_reg_alpha,
            reg_lambda=config.xgb_reg_lambda,
            n_jobs=config.n_jobs,
            random_state=config.seed,
            verbosity=0
        )
    }


def train_ml_models(
    config: TrainConfig,
    X_train_tfidf,
    X_test_tfidf,
    Y_train_scaled: np.ndarray,
    Y_test: np.ndarray,
    scaler: StandardScaler,
    target_cols: List[str]
) -> Tuple[Dict, Dict]:
    """
    训练所有 ML 模型。
    
    Returns:
        results_summary: 评估结果字典
        speed_stats: 速度统计字典
    """
    print("\n" + "="*60)
    print("[STEP] Training Traditional ML Models (TF-IDF)")
    print("="*60)
    
    ml_models = create_ml_models(config)
    results_summary = {}
    speed_stats = {}
    
    for name, model in ml_models.items():
        print(f"\n[TRAIN] {name}...")
        
        # 包装为多输出回归器
        wrapper = MultiOutputRegressor(model, n_jobs=config.n_jobs)
        
        # 训练
        start_time = time.time()
        wrapper.fit(X_train_tfidf, Y_train_scaled)
        train_time = time.time() - start_time
        print(f"  Training time: {train_time:.2f}s")
        
        # 保存模型
        model_filename = f'{config.ml_models_dir}/predictor_{name.replace("+", "_").lower().replace("tfidf_", "")}.pkl'
        try:
            with open(model_filename, 'wb') as f:
                pickle.dump(wrapper, f)
            print(f"  Model saved to: {model_filename}")
        except Exception as e:
            print(f"  [WARN] Failed to save {name}: {e}")
        
        # 预测与评估
        y_pred_scaled = wrapper.predict(X_test_tfidf)
        y_pred_final = scaler.inverse_transform(y_pred_scaled)
        
        metrics = evaluate_predictions(Y_test, y_pred_final, name, target_cols)
        results_summary[name] = metrics
        print(f"  MSE_Avg: {metrics['MSE_Avg']:.4f} | MAE_Avg: {metrics['MAE_Avg']:.4f} | R2_Avg: {metrics['R2_Avg']:.4f}")
        
        # 速度测试 (多次实验取平均)
        print(f"  Benchmarking inference speed ({config.speed_test_runs} runs avg)...")
        ml_times = []
        for b in config.speed_batch_sizes:
            X_sample = X_test_tfidf[:b]
            
            # 预热
            for _ in range(config.speed_warmup_runs):
                wrapper.predict(X_sample)
            
            # 多次测试取平均
            run_times = []
            for _ in range(config.speed_test_runs):
                t0 = time.time()
                wrapper.predict(X_sample)
                run_times.append((time.time() - t0) * 1000)
            
            avg_time = np.mean(run_times)
            ml_times.append(avg_time)
        speed_stats[name] = ml_times
        
        # 打印选择的最佳 alpha（如果是 RidgeCV）
        if hasattr(model, 'alpha_'):
            print(f"  [RidgeCV] Best alpha selected: {model.alpha_:.4f}")
    
    return results_summary, speed_stats


def save_ml_artifacts(
    config: TrainConfig,
    tfidf: TfidfVectorizer,
    ml_models_dir: str
):
    """保存 ML 相关工件供 IQN 使用"""
    print("\n[STEP] Saving TF-IDF Vectorizer and Ridge Model for IQN...")
    
    # 保存 TF-IDF Vectorizer
    with open('tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
    print("  tfidf_vectorizer.pkl saved.")
    
    # 复制 Ridge 模型
    ridge_path = f'{ml_models_dir}/predictor_ridge.pkl'
    if os.path.exists(ridge_path):
        with open(ridge_path, 'rb') as f_in, open('tfidf_ridge_model.pkl', 'wb') as f_out:
            f_out.write(f_in.read())
        print("  tfidf_ridge_model.pkl saved.")

# ==========================================
# LLM 微调模块
# ==========================================

class RegressionDataset(Dataset):
    """回归任务数据集"""
    def __init__(self, texts: List[str], labels: np.ndarray, tokenizer, max_len: int = 128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = torch.tensor(self.labels[item], dtype=torch.float)
        encoding = self.tokenizer(
            text, 
            max_length=self.max_len, 
            truncation=True, 
            padding="max_length", 
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": label
        }


def compute_metrics_fn(eval_pred):
    """计算评估指标"""
    predictions, labels = eval_pred
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    mse = mean_squared_error(labels, predictions)
    mae = mean_absolute_error(labels, predictions)
    return {"mse": mse, "mae": mae}


def train_llm_model(
    config: TrainConfig,
    model_name: str,
    model_path: str,
    X_train: List[str],
    X_valid: List[str],
    X_test: List[str],
    Y_train_scaled: np.ndarray,
    Y_valid_scaled: np.ndarray,
    Y_test_scaled: np.ndarray,
    Y_test: np.ndarray,
    scaler: StandardScaler,
    target_cols: List[str],
    num_labels: int,
    device: torch.device
) -> Tuple[Optional[Dict], Optional[List]]:
    """
    训练单个 LLM 模型。
    
    Returns:
        metrics: 评估指标字典
        speed_times: 速度测试结果列表
    """
    print(f"\n{'='*60}")
    print(f"[LLM] Training {model_name}")
    print(f"{'='*60}")
    
    try:
        # 加载 tokenizer 和模型
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path, 
            num_labels=num_labels,
            problem_type="regression", 
            trust_remote_code=True
        ).to(device)
        
        if hasattr(model.config, 'pad_token_id') and model.config.pad_token_id is None:
            model.config.pad_token_id = tokenizer.pad_token_id
             
    except Exception as e:
        print(f"[ERROR] Failed to load {model_name}: {e}")
        return None, None

    # DeBERTa 使用专用配置
    is_deberta = "deberta" in model_name.lower()
    if is_deberta:
        max_length = config.deberta_max_length
        learning_rate = config.deberta_learning_rate
        num_epochs = config.deberta_epochs
        warmup_ratio = config.deberta_warmup_ratio
        weight_decay = config.deberta_weight_decay
        print(f"  [DeBERTa] Using optimized config: lr={learning_rate}, epochs={num_epochs}, max_len={max_length}")
    else:
        max_length = config.llm_max_length
        learning_rate = config.llm_learning_rate
        num_epochs = config.llm_epochs
        warmup_ratio = config.llm_warmup_ratio
        weight_decay = config.llm_weight_decay

    # 创建数据集
    train_ds = RegressionDataset(X_train, Y_train_scaled, tokenizer, max_length)
    valid_ds = RegressionDataset(X_valid, Y_valid_scaled, tokenizer, max_length)
    test_ds = RegressionDataset(X_test, Y_test_scaled, tokenizer, max_length)

    # FP16 设置（T5 不支持）
    use_fp16 = True
    if "t5" in model_name.lower():
        print("  T5 model detected, disabling fp16.")
        use_fp16 = False

    # 训练参数
    training_args = TrainingArguments(
        output_dir=f"{config.results_dir}/{model_name}",
        num_train_epochs=num_epochs,
        per_device_train_batch_size=config.llm_train_batch_size,
        per_device_eval_batch_size=config.llm_eval_batch_size,
        gradient_accumulation_steps=config.llm_gradient_accumulation_steps,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type="cosine_with_restarts",  # 使用带重启的余弦退火
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        fp16=use_fp16,
        report_to="none",
        dataloader_num_workers=0,
        seed=config.seed
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        compute_metrics=compute_metrics_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=config.llm_patience)],
        tokenizer=tokenizer 
    )

    # 训练
    print(f"[TRAIN] Starting training...")
    trainer.train()

    best_model_path = trainer.state.best_model_checkpoint
    print(f"\n  *** Best checkpoint: {best_model_path} ***")

    # 加载最佳模型进行预测
    if best_model_path:
        model = AutoModelForSequenceClassification.from_pretrained(
            best_model_path, 
            num_labels=num_labels, 
            problem_type="regression", 
            trust_remote_code=True
        ).to(device)

    # 预测
    print(f"[EVAL] Predicting on test set...")
    preds_output = trainer.predict(test_ds)
    y_pred_scaled = preds_output.predictions
    
    if isinstance(y_pred_scaled, tuple):
        y_pred_scaled = y_pred_scaled[0]
    
    y_pred_final = scaler.inverse_transform(y_pred_scaled)
    
    metrics = evaluate_predictions(Y_test, y_pred_final, model_name, target_cols)
    print(f"  MSE_Avg: {metrics['MSE_Avg']:.4f} | MAE_Avg: {metrics['MAE_Avg']:.4f} | R2_Avg: {metrics['R2_Avg']:.4f}")

    # 速度测试 (多次实验取平均)
    print(f"[BENCH] Benchmarking inference speed ({config.speed_test_runs} runs avg)...")
    model.eval()
    llm_times = []
    
    sample_texts = X_test[:64]
    while len(sample_texts) < 64:
        sample_texts += sample_texts
    sample_texts = sample_texts[:64]

    for b in config.speed_batch_sizes:
        batch_txt = sample_texts[:b]
        inputs = tokenizer(
            batch_txt, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=max_length  # 使用对应模型的 max_length
        ).to(device)
        
        # 预热多次
        for _ in range(config.speed_warmup_runs):
            with torch.no_grad():
                _ = model(**inputs)
            torch.cuda.synchronize()
        
        # 多次测试取平均
        run_times = []
        for _ in range(config.speed_test_runs):
            torch.cuda.synchronize()
            start = time.time()
            with torch.no_grad():
                _ = model(**inputs)
            torch.cuda.synchronize()
            run_times.append((time.time() - start) * 1000)
        
        avg_time = np.mean(run_times)
        llm_times.append(avg_time)
    
    # 清理显存
    del model, trainer
    torch.cuda.empty_cache()
    
    return metrics, llm_times


def train_all_llms(
    config: TrainConfig,
    X_train: List[str],
    X_valid: List[str],
    X_test: List[str],
    Y_train_scaled: np.ndarray,
    Y_valid_scaled: np.ndarray,
    Y_test_scaled: np.ndarray,
    Y_test: np.ndarray,
    scaler: StandardScaler,
    target_cols: List[str],
    num_labels: int,
    device: torch.device,
    results_summary: Dict,
    speed_stats: Dict
):
    """训练所有 LLM 模型"""
    print("\n" + "="*60)
    print("[STEP] Fine-tuning LLM Models")
    print("="*60)
    
    for name, path in config.model_paths.items():
        metrics, times = train_llm_model(
            config, name, path,
            X_train, X_valid, X_test,
            Y_train_scaled, Y_valid_scaled, Y_test_scaled,
            Y_test, scaler, target_cols, num_labels, device
        )
        if metrics is not None:
            results_summary[name] = metrics
            speed_stats[name] = times

# ==========================================
# 结果保存与可视化模块
# ==========================================

def save_core_artifacts(scaler: StandardScaler, target_cols: List[str]):
    """保存 IQN 所需的核心工件"""
    print("\n[STEP] Saving Core Artifacts for IQN Environment...")
    
    # 保存 Scaler (同时保存两个名称以保持兼容性)
    for scaler_name in ['iqn_scaler.pkl', 'ppo_scaler.pkl']:
        with open(scaler_name, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"  {scaler_name} saved.")
    
    # 保存目标列名 (同时保存两个名称以保持兼容性)
    for cols_name in ['iqn_target_cols.pkl', 'ppo_target_cols.pkl']:
        with open(cols_name, 'wb') as f:
            pickle.dump(target_cols, f)
        print(f"  {cols_name} saved.")


def save_results(results_summary: Dict, speed_stats: Dict, config: TrainConfig):
    """保存评估结果和速度统计"""
    print("\n" + "="*60)
    print("[STEP] Saving Final Results")
    print("="*60)
    
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    
    # 创建结果 DataFrame
    results_df = pd.DataFrame(results_summary).T
    results_df = results_df.sort_values("MSE_Avg")
    
    # 打印摘要
    print("\n--- Model Performance Summary (Sorted by MSE_Avg) ---")
    print(results_df[["MSE_Avg", "MAE_Avg", "R2_Avg"]])
    
    # 保存 CSV
    results_df.to_csv("full_multi_model_benchmark_detailed.csv")
    print("\n  full_multi_model_benchmark_detailed.csv saved.")
    
    # 保存速度统计 JSON
    with open("full_multi_model_speed_stats.json", "w") as f:
        json.dump(speed_stats, f)
    print("  full_multi_model_speed_stats.json saved.")
    
    return results_df


def generate_plots(results_df: pd.DataFrame, speed_stats: Dict, config: TrainConfig):
    """生成可视化图表"""
    print("\n[STEP] Generating Plots...")
    
    # 图1: MSE 对比
    plt.figure(figsize=(14, 7))
    metrics_to_plot = results_df['MSE_Avg']
    colors = ['#ff6b6b' if 'TFIDF' in idx else '#4ecdc4' for idx in metrics_to_plot.index]
    bars = plt.bar(metrics_to_plot.index, metrics_to_plot.values, color=colors)
    plt.title('Average MSE Comparison (All Models - Lower is Better)', fontsize=14)
    plt.ylabel('Mean Squared Error (MSE_Avg)', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval, f'{yval:.4f}', 
                va='bottom', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('mse_multi_model_benchmark_ALL.png', dpi=150)
    print("  mse_multi_model_benchmark_ALL.png saved.")
    
    # 图2: 推理速度对比
    plt.figure(figsize=(12, 7))
    
    for model_name, times in speed_stats.items():
        if not isinstance(times, list) or len(times) != len(config.speed_batch_sizes):
            print(f"  Skipping speed plot for {model_name}: data format mismatch.")
            continue
            
        if "TFIDF" in model_name:
            plt.plot(config.speed_batch_sizes, times, marker='x', linestyle='--', 
                    label=f"{model_name} (ML)", linewidth=2)
        else:
            plt.plot(config.speed_batch_sizes, times, marker='o', linestyle='-', 
                    label=f"{model_name} (LLM)", linewidth=2)

    plt.title('Inference Time vs Batch Size (Log Scale)', fontsize=14)
    plt.xlabel('Batch Size', fontsize=12)
    plt.ylabel('Total Inference Time (ms) - Log Scale', fontsize=12)
    plt.yscale('log')
    plt.legend(loc='best', fontsize='small')
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.xticks(config.speed_batch_sizes)
    plt.tight_layout()
    plt.savefig('speed_multi_model_benchmark_LOG_SCALE.png', dpi=150)
    print("  speed_multi_model_benchmark_LOG_SCALE.png saved.")

# ==========================================
# 主函数
# ==========================================

def main():
    """主训练流程"""
    print("\n" + "="*60)
    print(" Predictor Training Script - Optimized Version")
    print("="*60)
    
    # 1. 环境初始化
    device = setup_environment(CONFIG)
    
    # 2. 加载数据
    (X_train, Y_train, X_valid, Y_valid, X_test, Y_test, 
     target_cols, num_labels) = load_all_data(CONFIG)
    
    # 3. 标准化目标
    scaler, Y_train_scaled, Y_valid_scaled, Y_test_scaled = scale_targets(
        Y_train, Y_valid, Y_test
    )
    
    # 4. 创建 TF-IDF 特征
    print("\n[STEP] Creating TF-IDF Features...")
    tfidf = create_tfidf_vectorizer(CONFIG)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    print(f"  TF-IDF feature shape: {X_train_tfidf.shape}")
    
    # 5. 训练 ML 模型
    results_summary, speed_stats = train_ml_models(
        CONFIG, X_train_tfidf, X_test_tfidf, 
        Y_train_scaled, Y_test, scaler, target_cols
    )
    
    # 6. 保存 ML 工件
    save_ml_artifacts(CONFIG, tfidf, CONFIG.ml_models_dir)
    
    # 7. 训练 LLM 模型
    train_all_llms(
        CONFIG,
        X_train, X_valid, X_test,
        Y_train_scaled, Y_valid_scaled, Y_test_scaled,
        Y_test, scaler, target_cols, num_labels, device,
        results_summary, speed_stats
    )
    
    # 8. 保存核心工件
    save_core_artifacts(scaler, target_cols)
    
    # 9. 保存结果
    results_df = save_results(results_summary, speed_stats, CONFIG)
    
    # 10. 生成图表
    generate_plots(results_df, speed_stats, CONFIG)
    
    print("\n" + "="*60)
    print(" All tasks completed successfully!")
    print("="*60)
    print("\nOutput files:")
    print("  - full_multi_model_benchmark_detailed.csv")
    print("  - full_multi_model_speed_stats.json")
    print("  - tfidf_vectorizer.pkl")
    print("  - tfidf_ridge_model.pkl")
    print("  - iqn_scaler.pkl / ppo_scaler.pkl")
    print("  - iqn_target_cols.pkl / ppo_target_cols.pkl")
    print("  - mse_multi_model_benchmark_ALL.png")
    print("  - speed_multi_model_benchmark_LOG_SCALE.png")
    print("\nReminder: Note the LLM best checkpoint paths for your IQN script.")


if __name__ == "__main__":
    main()
