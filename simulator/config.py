"""
LLM Scheduler Configuration Module (V2.26 - Simulated Latency Test Version)

Based on V2.25 improvements:
- Use simulated latency instead of real latency during testing for fully reproducible results
- Validation and test results are fully consistent
"""
from dataclasses import dataclass, field
from typing import List, Dict
import torch

@dataclass
class Config:
    """Scheduler core configuration"""
    # Path settings
    data_dir: str = "dataset/predictor_data"
    out_path: str = "./iqn_results_v2_26"
    run_name: str = "iqn_scheduler_v2_26"
    device: str = "cuda:4" if torch.cuda.is_available() else "cpu"
    
    state_scaler_path: str = "./iqn_results_v2_26/state_scaler.pkl"
    
    # Predictor model paths
    deberta_predictor_path: str = "./predictor/results_multi/deberta-v3-base/checkpoint-464"
    ml_vectorizer_path: str = "./predictor/tfidf_vectorizer.pkl"
    ml_model_path: str = "./predictor/tfidf_ridge_model.pkl"
    scaler_path: str = "./predictor/ppo_scaler.pkl"
    target_cols_path: str = "./predictor/ppo_target_cols.pkl"
    
    # Predictor latency simulation (seconds)
    PREDICTOR_LATENCY_NN: float = 0.05
    PREDICTOR_LATENCY_ML: float = 0.005
    PREDICTOR_LATENCY_GT: float = 0.001
    
    seed: int = 42
    
    # === V2.26 core: use simulated latency during testing ===
    use_real_latency_in_test: bool = False  # Use simulated latency in test for reproducibility
    
    # === V2.19 core: enhanced mixed predictor training ===
    use_mixed_predictor: bool = True
    predictor_probs: Dict[str, float] = field(default_factory=lambda: {
        "GroundTruth": 0.30,
        "DeBERTa": 0.40,
        "TFIDF": 0.30,
    })
    mixed_curriculum: bool = True
    curriculum_stages: List[tuple] = field(default_factory=lambda: [
        (0.00, 0.15, 0.40),
        (0.15, 0.35, 0.20),
        (0.35, 0.60, 0.10),
        (0.60, 1.00, 0.00),
    ])
    
    # V2.25: full test during validation
    full_test_in_validation: bool = True
    full_test_lambdas: List[float] = field(default_factory=lambda: [4.0, 6.0, 8.0, 10.0, 12.0])
    use_full_test_for_best: bool = True
    
    # Uncertainty-aware configuration
    use_uncertainty_aware: bool = True
    confidence_threshold: float = 0.60
    low_confidence_acc_scale: float = 0.6
    low_confidence_safe_bonus: float = 0.35
    confidence_source: str = "predictor_type"
    predictor_confidence: dict = field(default_factory=lambda: {
        "GroundTruth": 1.0,
        "DeBERTa": 0.65,
        "TFIDF": 0.55,
    })
    include_confidence_in_state: bool = True
    
    # Simulation environment parameters
    interval: float = 0.1
    train_lambda_min: float = 3.0
    train_lambda_max: float = 10.0
    eval_lambdas: List[float] = field(default_factory=lambda: [4.0, 6.0, 8.0, 10.0, 12.0])
    validate_lambdas: List[float] = field(default_factory=lambda: [4.0, 6.0, 10.0])
    max_requests_per_episode: int = 1000
    
    # GPU memory token limits
    model_capacity: dict = field(default_factory=lambda: {
        'Qwen2.5-1.5B-Instruct-AWQ': {'prefill': 3600, 'decode': 7200},
        'Qwen2.5-3B-Instruct-AWQ':   {'prefill': 2800, 'decode': 5600},
        'Qwen2.5-7B-Instruct-AWQ':   {'prefill': 1800, 'decode': 3600},
    })
    max_prefill_tokens: int = 1800
    max_decode_tokens: int = 3600
    
    # SAA Agent parameters
    saa_sample_count: int = 10
    saa_percentile: int = 95
    
    # === IQN hyperparameters ===
    lr: float = 1.6e-4
    lr_min: float = 1e-5
    warmup_episodes: int = 60
    gamma: float = 0.99
    batch_size: int = 128
    buffer_size: int = 65000
    target_update_freq: int = 45
    tau: float = 0.01
    
    # Network architecture
    n_embedding: int = 136
    n_cos: int = 64
    num_quantiles: int = 48
    hidden_dim: int = 272
    num_hidden_layers: int = 2
    
    # Regularization
    dropout_rate: float = 0.15
    weight_decay: float = 3e-5
    
    # CVaR risk control
    cvar_eta: float = 0.26
    
    n_step: int = 3
    
    # Exploration parameters
    eps_start: float = 0.18
    eps_end: float = 0.02
    eps_decay: int = 35000
    
    # Training epochs
    max_episodes: int = 300
    eval_interval: int = 10
    save_interval: int = 10
    
    # === Score formula weights ===
    w_score_acc: float = 1.0
    w_score_lat: float = 0.018
    w_score_cvar: float = 0.020
    cvar_alpha: float = 0.90
    
    # === Reward function ===
    w_acc_correct: float = 4.0
    w_acc_wrong: float = -0.22
    w_latency: float = -0.10
    w_queue_penalty: float = -0.48
    w_load_balance: float = 0.45
    w_capacity_bonus: float = 0.48
    w_capacity_warning: float = -1.35
    capacity_warning_threshold: float = 0.70
    w_model_quality: List[float] = field(default_factory=lambda: [0.0, 0.14, 0.36])
    w_speed_bonus: List[float] = field(default_factory=lambda: [0.035, 0.012, 0.0])
    w_invalid_action: float = -8.5
    
    reward_scale: float = 0.1
    reward_clip: float = 10.0
    max_grad_norm: float = 5.0
    
    # Behavior cloning
    use_behavior_cloning: bool = True
    bc_expert_agents: List[str] = field(default_factory=lambda: ["Myopic", "MaxWeight", "Whittle"])
    bc_data_episodes: int = 50
    bc_pretrain_epochs: int = 55
    bc_lr: float = 1e-4
    bc_expert_data_path: str = "./iqn_results_v2_26/expert_data.pkl"
    
    use_dynamic_lambda: bool = True


SERVICE_DURATIONS = {
    'Qwen2.5-1.5B-Instruct-AWQ': [
        lambda x, y: 0.06105718 + 0.00012060*x + 0.00005208*(x**2) - 0.00014441*y + 0.00000016*(y**2) + 0.00002706*x*y, 
        lambda x, y: 1.15609104 - 0.04383822*x + 0.00048962*(x**2) - 0.00284982*y + 0.00000676*(y**2) + 0.00016131*x*y
    ],
    'Qwen2.5-3B-Instruct-AWQ': [
        lambda x, y: 0.07037220 - 0.00008157*x + 0.00006790*(x**2) - 0.00022654*y + 0.00000031*(y**2) + 0.00005749*x*y,
        lambda x, y: 0.62678437 - 0.05684343*x + 0.00067355*(x**2) + 0.00014953*y + 0.00000567*(y**2) + 0.00020194*x*y
    ],
    'Qwen2.5-7B-Instruct-AWQ': [
        lambda x, y: 0.06174052 - 0.00771201*x + 0.00044132*(x**2) - 0.00017390*y + 0.00000016*(y**2) + 0.00013878*x*y,
        lambda x, y: -2.11236387 - 0.03763925*x - 0.00035354*(x**2) + 0.01094473*y - 0.00000194*(y**2) + 0.00016473*x*y
    ]
}

MODEL_LIST = list(SERVICE_DURATIONS.keys())
MODEL_MAP = {name: i for i, name in enumerate(MODEL_LIST)}
NUM_MODELS = len(MODEL_LIST)
MODEL_TOKENIZER_MAP = {k: f"/Data/public/{k}" for k in MODEL_LIST}
BASE_METRICS = ["log_response_len_mean", "log_response_len_std", "accuracy"]
NUM_METRICS = len(BASE_METRICS)
