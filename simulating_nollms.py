import os
import fire
import random
import time
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple

# ==========================================
# 1. 配置与基础常量
# ==========================================

@dataclass
class CONFIG:
    # 路径设置
    data_dir: str = "dataset/predictor_data"
    out_path: str = "./ppo_results"
    run_name: str = "ppo_scheduler_v29_optimized" # 版本更新
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    # Scaler 保存路径
    state_scaler_path: str = "./predictor/state_scaler.pkl"
    
    # --- 预测器模型路径 ---
    deberta_predictor_path: str = "./predictor/results_multi/deberta-v3-base/checkpoint-678"
    ml_vectorizer_path: str = "./predictor/tfidf_vectorizer.pkl"
    ml_model_path: str = "./predictor/tfidf_ridge_model.pkl"
    scaler_path: str = "./predictor/ppo_scaler.pkl"
    target_cols_path: str = "./predictor/ppo_target_cols.pkl"
    
    # --- 预测器延迟模拟 (秒) [根据用户提供数据更新] ---
    PREDICTOR_LATENCY_NN: float = 0.0168  # DeBERTa 真实推理时间
    PREDICTOR_LATENCY_ML: float = 0.0016  # Ridge 真实推理时间
    PREDICTOR_LATENCY_GT: float = 0.0001  # GroundTruth 几乎无延迟
    
    seed: int = 42
    
    # 模拟环境参数
    interval: float = 0.1
    train_lambda_min: float = 2.0
    train_lambda_max: float = 8.0
    eval_lambdas: List[float] = field(default_factory=lambda: [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    max_requests_per_episode: int = 900
    
    # GPU 显存 Token 限制
    max_prefill_tokens: int = 4096 * 2
    max_decode_tokens: int = 4096 * 4
    
    # SAA 启发式基线参数
    saa_sample_count: int = 10
    saa_percentile: int = 95
    
    # PPO 超参数 [优化: 增大LR，减小Batch以增加更新频率]
    lr: float = 5e-4          # 之前是 1e-5，太小了，配合小网络需增大
    gamma: float = 0.98       # 稍微降低远期奖励权重，关注当前吞吐
    eps_clip: float = 0.2
    k_epochs: int = 4         # 减少每次更新的轮数，防止过拟合旧策略
    update_timestep: int = 2048 # 缩短更新间隔
    batch_size: int = 128     # 减小 batch size
    max_episodes: int = 500
    
    # GAE Parameter
    gae_lambda: float = 0.95

    # 奖励函数权重 [优化: 调整权衡]
    w_true_acc: float = 15.0        # 提高正确奖励
    w_true_error: float = 8.0       # 提高错误惩罚
    w_latency_penalty: float = 1.0  # 提高延迟惩罚 (原 0.5)，迫使模型选择小模型
    w_holding_cost: float = 0.02    # 稍微增加排队成本
    w_invalid_action: float = -5.0  # 降低无效动作惩罚，避免 early training 陷入局部极小值

# --- 常量 ---
service_durations = {
    'Qwen2.5-1.5B-Instruct-AWQ': [
        lambda x, y: 0.02781 + 0.00217*x + 0.00017*y + 0.00011*x**2 + 0.00001*x*y, 
        lambda x, y: (-0.04293 - 0.02890 * x + 0.00801 * y + 0.00327 * x**2 + 0.00004 * x * y - 0.00001 * y**2 - 0.00007 * x**3)
    ],
    'Qwen2.5-3B-Instruct-AWQ': [
        lambda x, y: (0.07551 + 0.00416 * x - 0.00055 * y + 0.00001 * x**2 + 0.00004 * x * y),
        lambda x, y: (1.67059 - 0.02431 * x - 0.00628 * y + 0.00403 * x**2 - 0.00003 * x * y + 0.00004 * y**2 - 0.00008 * x**3)
    ],
    'Qwen2.5-7B-Instruct-AWQ': [
        lambda x, y: (0.03968 + 0.00940 * x - 0.00022 * y - 0.00058 * x**2 + 0.00008 * x * y),
        lambda x, y: (-0.60480 - 0.01231 * x + 0.01437 * y - 0.00091 * x**2 + 0.00019 * x * y - 0.00001 * y**2 + 0.00017 * x**3 - 0.00001 * (x**2) * y)
    ]
}
MODEL_LIST = list(service_durations.keys())
MODEL_MAP = {name: i for i, name in enumerate(MODEL_LIST)}
NUM_MODELS = len(MODEL_LIST)
MODEL_TOKENIZER_MAP = {k: f"/Data/public/{k}" for k in MODEL_LIST}
BASE_METRICS = ["log_response_len_mean", "log_response_len_std", "accuracy"]
NUM_METRICS = len(BASE_METRICS)

# ==========================================
# 2. 模拟器核心组件
# ==========================================

class RequestStatus:
    WAITING_FOR_PREDICTION = 0
    WAITING_FOR_SCHEDULING = 1
    PREFILLING = 2
    DECODING = 3
    COMPLETED = 4

@dataclass
class Request:
    id: str
    raw_text: str
    prompt_len: int = 0
    prompt_len_dict: Dict[str, int] = field(default_factory=dict)
    candidates_data: Dict[str, Any] = field(default_factory=dict)
    predicted_features: Optional[np.ndarray] = None
    status: int = RequestStatus.WAITING_FOR_PREDICTION
    assigned_model: Optional[str] = None
    actual_response_len: int = 0
    is_correct: int = 0
    prefill_progress_pct: float = 0.0 
    decode_progress_pct: float = 0.0
    arrival_time: float = 0.0
    prediction_start_time: float = 0.0
    prediction_end_time: float = 0.0
    schedule_start_time: float = 0.0
    schedule_end_time: float = 0.0
    prefill_start_time: float = 0.0
    prefill_end_time: float = 0.0
    decode_start_time: float = 0.0
    decode_end_time: float = 0.0

class LLMServer:
    def __init__(self, model_name: str, config: CONFIG, tokenizer_path: str):
        self.name = model_name
        self.config = config
        self.prefill_queue: List[Request] = []
        self.decode_queue: List[Request] = []
        self.funcs = service_durations.get(model_name)
        self.max_prefill_tokens = config.max_prefill_tokens
        self.max_decode_tokens = config.max_decode_tokens
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        except Exception:
            self.tokenizer = None 

    def tokenize(self, text: str) -> int:
        if self.tokenizer: return len(self.tokenizer.encode(text))
        else: return max(1, int(len(text) / 3.5))

    def get_token_loads(self) -> Tuple[int, int]:
        prefill_load = sum(r.prompt_len for r in self.prefill_queue)
        decode_load = sum(r.actual_response_len for r in self.decode_queue)
        return prefill_load, decode_load

    def can_accept(self, req: Request) -> bool:
        prompt_len = req.prompt_len_dict[self.name]
        if req.predicted_features is None: return False 
        pred_log_mean = req.predicted_features[MODEL_MAP[self.name]][0]
        estimated_decode_len = int(np.exp(pred_log_mean))
        current_prefill, current_decode = self.get_token_loads()
        can_fit_prefill = (current_prefill + prompt_len) <= self.max_prefill_tokens
        can_fit_decode = (current_decode + estimated_decode_len) <= self.max_decode_tokens
        return can_fit_prefill and can_fit_decode

    def receive_request(self, req: Request, global_time: float):
        req.prompt_len = req.prompt_len_dict[self.name]
        req.prefill_start_time = global_time
        req.status = RequestStatus.PREFILLING
        self.prefill_queue.append(req)

    def step(self, interval: float, global_time: float) -> List[Request]:
        finished_reqs = []
        batch_size_p = len(self.prefill_queue)
        completed_prefill = []
        if batch_size_p > 0:
            for req in self.prefill_queue:
                dur = self.funcs[0](batch_size_p, req.prompt_len)
                dur = max(0.001, dur)
                req.prefill_progress_pct += interval / dur
                if req.prefill_progress_pct >= 1.0: completed_prefill.append(req)
            for req in completed_prefill:
                req.status = RequestStatus.DECODING
                req.prefill_end_time = global_time
                req.decode_start_time = global_time
                self.prefill_queue.remove(req)
                self.decode_queue.append(req)

        batch_size_d = len(self.decode_queue)
        completed_decode = []
        if batch_size_d > 0:
            for req in self.decode_queue:
                dur = self.funcs[1](batch_size_d, req.actual_response_len)
                dur = max(0.001, dur)
                req.decode_progress_pct += interval / dur
                if req.decode_progress_pct >= 1.0: completed_decode.append(req)
            for req in completed_decode:
                req.status = RequestStatus.COMPLETED
                req.decode_end_time = global_time
                self.decode_queue.remove(req)
                finished_reqs.append(req)
        return finished_reqs

    def get_state(self) -> List[float]:
        prefill_load, decode_load = self.get_token_loads()
        prefill_pct = min(1.0, prefill_load / self.max_prefill_tokens)
        decode_pct = min(1.0, decode_load / self.max_decode_tokens)
        return [len(self.prefill_queue) / 100.0, len(self.decode_queue) / 100.0, prefill_pct, decode_pct]

# ==========================================
# 3. 预测器模块
# ==========================================

class BasePredictor:
    def __init__(self, config: CONFIG):
        self.name = "Base"
        self.config = config
        self.latency = 0.0
        self._load_common_artifacts()
    def _load_common_artifacts(self):
        try:
            with open(self.config.scaler_path, 'rb') as f: self.scaler = pickle.load(f)
            with open(self.config.target_cols_path, 'rb') as f: self.target_cols_from_training = pickle.load(f)
        except FileNotFoundError: pass
        self.col_to_matrix_map = {}
        model_map_ppo = {name: i for i, name in enumerate(MODEL_LIST)}
        metric_map_ppo = {name: i for i, name in enumerate(BASE_METRICS)}
        if hasattr(self, 'target_cols_from_training'):
            for vec_idx, col_name in enumerate(self.target_cols_from_training):
                for m_name in MODEL_LIST:
                    if col_name.startswith(m_name):
                        metric_name = col_name[len(m_name)+1:]
                        if metric_name in metric_map_ppo:
                            self.col_to_matrix_map[vec_idx] = (model_map_ppo[m_name], metric_map_ppo[metric_name])
                            break
    def _fill_req_features(self, requests: List[Request], predictions_raw: np.ndarray):
        for i, req in enumerate(requests):
            raw_pred_vector = predictions_raw[i]
            pred_matrix = np.zeros((NUM_MODELS, NUM_METRICS))
            for vec_idx, (row_idx, col_idx) in self.col_to_matrix_map.items():
                pred_matrix[row_idx][col_idx] = raw_pred_vector[vec_idx]
            req.predicted_features = pred_matrix
    def predict(self, requests: List[Request]): raise NotImplementedError

class GroundTruthPredictor(BasePredictor):
    def __init__(self, config: CONFIG):
        super().__init__(config)
        self.name = "GroundTruth"
        self.latency = self.config.PREDICTOR_LATENCY_GT
        print(f"[{self.name}] Predictor initialized (Oracle Mode, Latency: {self.latency}s).")
    def predict(self, requests: List[Request]):
        for req in requests:
            if req.predicted_features is not None: continue
            pred_matrix = np.zeros((NUM_MODELS, NUM_METRICS))
            for i, model_name in enumerate(MODEL_LIST):
                model_idx = MODEL_MAP[model_name]
                if model_name in req.candidates_data:
                    data = req.candidates_data[model_name]
                    pred_matrix[model_idx, 0] = data['log_response_len_mean']
                    pred_matrix[model_idx, 1] = data['log_response_len_std']
                    pred_matrix[model_idx, 2] = data['accuracy']
                else: pred_matrix[model_idx, :] = [5.0, 0.1, 0.5] 
            req.predicted_features = pred_matrix

class DeBERTaPredictor(BasePredictor):
    def __init__(self, config: CONFIG):
        super().__init__(config)
        self.name = "DeBERTa"
        self.latency = self.config.PREDICTOR_LATENCY_NN
        print(f"[{self.name}] Loading DeBERTa model from: {self.config.deberta_predictor_path}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.deberta_predictor_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.config.deberta_predictor_path).to(self.config.device).eval()
        except Exception as e: print(f"Error loading DeBERTa: {e}"); raise e
    @torch.no_grad()
    def predict(self, requests: List[Request]):
        reqs_to_predict = [r for r in requests if r.predicted_features is None]
        if not reqs_to_predict: return
        texts = [r.raw_text for r in reqs_to_predict]
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.config.device)
        logits_scaled = self.model(**inputs).logits
        preds_raw = self.scaler.inverse_transform(logits_scaled.cpu().numpy())
        self._fill_req_features(reqs_to_predict, preds_raw)

class MLPredictor(BasePredictor):
    def __init__(self, config: CONFIG):
        super().__init__(config)
        self.name = "TFIDF+Ridge"
        self.latency = self.config.PREDICTOR_LATENCY_ML
        print(f"[{self.name}] Loading ML models...")
        try:
            with open(self.config.ml_vectorizer_path, 'rb') as f: self.vectorizer = pickle.load(f)
            with open(self.config.ml_model_path, 'rb') as f: self.model = pickle.load(f)
        except Exception as e: print(f"Error loading ML: {e}"); raise e
    def predict(self, requests: List[Request]):
        reqs_to_predict = [r for r in requests if r.predicted_features is None]
        if not reqs_to_predict: return
        texts = [r.raw_text for r in reqs_to_predict]
        texts_tfidf = self.vectorizer.transform(texts)
        preds_raw = self.scaler.inverse_transform(self.model.predict(texts_tfidf))
        self._fill_req_features(reqs_to_predict, preds_raw)

# ==========================================
# 4. 数据加载
# ==========================================

def load_dataset(path: str) -> List[Request]:
    full_data_path = os.path.join(config.data_dir, os.path.basename(path))
    print(f"Loading dataset from {full_data_path}...")
    try: df = pd.read_pickle(full_data_path)
    except FileNotFoundError: print(f"Fatal: Cannot find data file at {full_data_path}. Exiting."); raise
    requests = []
    grouped = df.groupby('id')
    for req_id, group in grouped:
        base_row = group.iloc[0]
        candidates_data = {}
        for _, row in group.iterrows():
            m_name = row['model']
            if m_name in MODEL_MAP:
                candidates_data[m_name] = {
                    "log_response_len_mean": row['log_response_len_mean'],
                    "log_response_len_std": row['log_response_len_std'],
                    "accuracy": row['accuracy']
                }
        req = Request(id=str(req_id), raw_text=base_row['raw_text'], candidates_data=candidates_data)
        requests.append(req)
    random.shuffle(requests)
    print(f"Loaded {len(requests)} requests.")
    return requests

# ==========================================
# 5. RL 环境 (LLMEnv)
# ==========================================

class LLMEnv:
    def __init__(self, config: CONFIG, predictor: BasePredictor, 
                 train_data: List[Request], valid_data: List[Request], test_data: List[Request],
                 use_real_latency: bool = False):
        self.config = config
        self.predictor = predictor
        self.train_data = train_data
        self.valid_data = valid_data
        self.test_data = test_data
        self.servers = {name: LLMServer(name, config, MODEL_TOKENIZER_MAP[name]) for name in MODEL_LIST}
        self.state_dim = (NUM_METRICS * NUM_MODELS) + (4 * NUM_MODELS) + 1
        self.action_dim = NUM_MODELS
        
        self.state_scaler = StandardScaler()
        self.is_scaler_fit = False
        self.use_real_latency = use_real_latency
        self._reset_simulation_state()

    def _reset_simulation_state(self):
        self.global_time = 0.0
        self.prediction_queue = []
        self.waiting_queue = []
        self.all_requests_in_episode = []
        self.next_arrival_idx = 0
        self.completed_requests = []
        for s in self.servers.values():
            s.prefill_queue = []
            s.decode_queue = []

    def fit_scaler(self, save_path=None):
        print("Fitting State Scaler with training data...")
        self.reset(mode='train', eval_lambda=5.0) 
        states = []
        for _ in range(1000): 
            state, mask = self._get_observation_raw()
            states.append(state)
            valid_actions = [i for i, m in enumerate(mask) if m == 1]
            if valid_actions:
                action = random.choice(valid_actions)
                self.step(action)
            else:
                self.advance_until_decision_or_done()
        
        if states:
            self.state_scaler.fit(np.array(states))
            self.is_scaler_fit = True
            print("State Scaler fitted.")
            if save_path:
                with open(save_path, 'wb') as f: pickle.dump(self.state_scaler, f)
                print(f"State Scaler saved to {save_path}")
        self._reset_simulation_state()

    def load_scaler(self, load_path):
        try:
            with open(load_path, 'rb') as f: self.state_scaler = pickle.load(f)
            self.is_scaler_fit = True
            print(f"State Scaler loaded from {load_path}")
        except FileNotFoundError:
            print(f"Warning: Scaler not found at {load_path}. Running unscaled.")

    def _get_action_mask(self, req: Request) -> np.ndarray:
        mask = np.zeros(NUM_MODELS, dtype=np.float32)
        for i, name in enumerate(MODEL_LIST):
            if self.servers[name].can_accept(req): mask[i] = 1.0
        return mask

    def _tokenize_req(self, req: Request):
        if req.prompt_len_dict: return
        for name, server in self.servers.items():
            req.prompt_len_dict[name] = server.tokenize(req.raw_text)

    def _handle_arrivals(self):
        while (self.next_arrival_idx < len(self.all_requests_in_episode) and
               self.all_requests_in_episode[self.next_arrival_idx][0] <= self.global_time):
            arrival_time, req = self.all_requests_in_episode[self.next_arrival_idx]
            req.arrival_time = arrival_time
            req.prediction_start_time = self.global_time
            
            # === 支持真实推理时间或常数模拟 ===
            if self.use_real_latency:
                t_start = time.time()
                self.predictor.predict([req]) 
                t_end = time.time()
                real_latency = t_end - t_start
                real_latency = max(0.0001, real_latency)
                req.prediction_end_time = self.global_time + real_latency
            else:
                req.prediction_end_time = self.global_time + self.predictor.latency
            # ================================================

            self._tokenize_req(req)
            self.prediction_queue.append(req)
            self.next_arrival_idx += 1

    def _process_prediction_queue(self):
        ready_for_scheduling = []
        self.prediction_queue.sort(key=lambda r: r.prediction_end_time)
        for req in self.prediction_queue:
            if self.global_time >= req.prediction_end_time:
                if req.predicted_features is None: self.predictor.predict([req])
                req.schedule_start_time = self.global_time
                req.status = RequestStatus.WAITING_FOR_SCHEDULING
                self.waiting_queue.append(req)
                ready_for_scheduling.append(req)
            else: break 
        self.prediction_queue = [req for req in self.prediction_queue if req not in ready_for_scheduling]

    def reset(self, mode='train', eval_lambda: Optional[float] = None):
        self._reset_simulation_state()
        if mode == 'train':
            data_source = self.train_data
            num_requests = self.config.max_requests_per_episode
            current_lambda = random.uniform(self.config.train_lambda_min, self.config.train_lambda_max)
        else:
            data_source = self.valid_data if mode == 'valid' else self.test_data
            num_requests = len(data_source)
            current_lambda = eval_lambda if eval_lambda is not None else self.config.eval_lambdas[0]
        
        if len(data_source) >= num_requests:
            start = random.randint(0, len(data_source) - num_requests)
            episode_data = data_source[start : start + num_requests]
        else: episode_data = data_source[:num_requests]
            
        current_time = 0.0
        for req in episode_data:
            new_req = Request(id=req.id, raw_text=req.raw_text, candidates_data=req.candidates_data)
            inter_arrival_time = random.expovariate(current_lambda)
            current_time += inter_arrival_time
            self.all_requests_in_episode.append((current_time, new_req))
        
        self._handle_arrivals()
        self._process_prediction_queue()
        
        state, mask, done, r_finish, r_hold = self.advance_until_decision_or_done()
        return state, mask, done, r_finish, r_hold

    def _get_observation_raw(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.waiting_queue:
            return np.zeros(self.state_dim), np.zeros(self.action_dim)
        req = self.waiting_queue[0]
        if req.predicted_features is None: self.predictor.predict([req])
        req_feats = req.predicted_features.flatten()
        server_states = []
        for m in MODEL_LIST: server_states.extend(self.servers[m].get_state())
        queue_state = [len(self.waiting_queue) / 100.0]
        raw_state = np.concatenate([req_feats, np.array(server_states), np.array(queue_state)])
        mask = self._get_action_mask(req)
        return raw_state, mask

    def _get_observation(self) -> Tuple[np.ndarray, np.ndarray]:
        raw_state, mask = self._get_observation_raw()
        if self.is_scaler_fit:
            state = self.state_scaler.transform(raw_state.reshape(1, -1)).flatten()
        else: state = raw_state
        return state, mask

    def step(self, action: int) -> Tuple[np.ndarray, np.ndarray, float, bool, dict]:
        req = self.waiting_queue.pop(0)
        model_name = MODEL_LIST[action]
        server = self.servers[model_name]
        
        if not server.can_accept(req):
            self.waiting_queue.insert(0, req)
            return self._get_observation()[0], self._get_observation()[1], self.config.w_invalid_action, False, {"action_valid": False}

        req.schedule_end_time = self.global_time
        req.assigned_model = model_name
        stats = req.candidates_data.get(model_name)
        req.actual_response_len = max(1, int(np.random.lognormal(stats['log_response_len_mean'], stats['log_response_len_std'])))
        req.is_correct = np.random.binomial(1, stats['accuracy'])
        server.receive_request(req, self.global_time)
        
        reward = 0.0
        info = {"action_valid": True, "is_correct": req.is_correct}
        
        if self.waiting_queue:
            if self.waiting_queue[0].predicted_features is None: self.predictor.predict([self.waiting_queue[0]])
            
        next_state, next_mask = self._get_observation()
        return next_state, next_mask, reward, False, info

    def advance_time(self) -> Tuple[float, float]:
        self.global_time += self.config.interval
        r_finish_total = 0.0
        for s in self.servers.values():
            completed = s.step(self.config.interval, self.global_time)
            for req in completed:
                r_acc = self.config.w_true_acc if req.is_correct else -self.config.w_true_error
                r_lat = -self.config.w_latency_penalty * (req.decode_end_time - req.arrival_time)
                r_finish_total += (r_acc + r_lat)
            self.completed_requests.extend(completed)
        self._process_prediction_queue()
        self._handle_arrivals()
        total_reqs_in_system = len(self.waiting_queue) + len(self.prediction_queue)
        for s in self.servers.values():
            total_reqs_in_system += len(s.prefill_queue) + len(s.decode_queue)
        r_holding = -self.config.w_holding_cost * total_reqs_in_system
        return r_finish_total, r_holding
    
    def advance_until_decision_or_done(self) -> Tuple[np.ndarray, np.ndarray, bool, float, float]:
        total_finish = 0.0
        total_holding = 0.0
        while True:
            all_empty = (not self.waiting_queue and not self.prediction_queue and 
                         all(len(s.prefill_queue)==0 and len(s.decode_queue)==0 for s in self.servers.values()))
            is_done = (self.next_arrival_idx >= len(self.all_requests_in_episode) and all_empty)
            if is_done:
                return np.zeros(self.state_dim), np.zeros(self.action_dim), True, total_finish, total_holding
            if self.waiting_queue:
                state, mask = self._get_observation()
                if np.sum(mask) > 0: return state, mask, False, total_finish, total_holding
            rf, rh = self.advance_time()
            total_finish += rf
            total_holding += rh

# ==========================================
# 6. 策略 Agent (PPO, Greedy) - [MODEL ARCHITECTURE OPTIMIZED]
# ==========================================

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        # Decoupled Architecture
        HIDDEN_DIM = 256
        
        self.actor_net = nn.Sequential(
            nn.Linear(state_dim, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, action_dim)
        )
        
        self.critic_net = nn.Sequential(
            nn.Linear(state_dim, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, 1)
        )
        
        self._init_weights()

    def _init_weights(self):
        # Orthogonal Initialization
        for m in self.actor_net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        for m in self.critic_net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self):
        raise NotImplementedError

class PPO:
    def __init__(self, state_dim, action_dim, config: CONFIG):
        self.name = "PPO"
        self.config = config
        self.policy = ActorCritic(state_dim, action_dim).to(config.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=config.lr)
        self.policy_old = ActorCritic(state_dim, action_dim).to(config.device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.MseLoss = nn.MSELoss()

    def act(self, state, mask):
        state_t = torch.from_numpy(state).float().to(self.config.device)
        mask_t = torch.from_numpy(mask).bool().to(self.config.device)
        
        logits = self.policy_old.actor_net(state_t)
        
        logits = logits.masked_fill(mask_t == 0, -1e9)
        action_probs = nn.Softmax(dim=-1)(logits)
        
        if action_probs.sum() == 0 or torch.isnan(action_probs).any(): 
            action_probs = mask_t.float() / (mask_t.sum() + 1e-5)
            
        dist = Categorical(action_probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)

    @torch.no_grad()
    def act_deterministic(self, state, mask):
        state_t = torch.from_numpy(state).float().to(self.config.device)
        mask_t = torch.from_numpy(mask).bool().to(self.config.device)
        
        logits = self.policy.actor_net(state_t)
        
        logits = logits.masked_fill(mask_t == 0, -1e9)
        action_probs = nn.Softmax(dim=-1)(logits)
        if action_probs.sum() == 0: return 0 
        action = torch.argmax(action_probs).item()
        return action
        
    def update(self, memory):
        # 1. Prepare data
        old_states = torch.tensor(np.array(memory.states), dtype=torch.float32).to(self.config.device)
        old_masks = torch.tensor(np.array(memory.masks), dtype=torch.bool).to(self.config.device)
        old_actions = torch.tensor(memory.actions, dtype=torch.long).to(self.config.device)
        old_logprobs = torch.tensor(memory.logprobs, dtype=torch.float32).to(self.config.device)
        rewards = memory.rewards
        is_terminals = memory.is_terminals

        # 2. Compute Values for GAE
        with torch.no_grad():
            values = self.policy.critic_net(old_states).squeeze()
            
        # 3. Compute GAE
        advantages = []
        gae = 0
        next_value = 0 
        
        for step in reversed(range(len(rewards))):
            if is_terminals[step]:
                next_value = 0
                gae = 0
            
            delta = rewards[step] + self.config.gamma * next_value - values[step].item()
            gae = delta + self.config.gamma * self.config.gae_lambda * gae
            advantages.insert(0, gae)
            
            next_value = values[step].item()
            
        # Convert to tensor
        advantages = torch.tensor(advantages, dtype=torch.float32).to(self.config.device)
        returns = advantages + values # Target for Value Function
        
        # Normalize Advantages
        if advantages.std() > 1e-7:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-7)
        
        dataset_size = len(old_states)
        batch_size = self.config.batch_size
        indices = list(range(dataset_size))
        
        for _ in range(self.config.k_epochs):
            random.shuffle(indices)
            for start_idx in range(0, dataset_size, batch_size):
                end_idx = start_idx + batch_size
                batch_indices = indices[start_idx:end_idx]
                
                batch_states = old_states[batch_indices]
                batch_masks = old_masks[batch_indices]
                batch_actions = old_actions[batch_indices]
                batch_logprobs = old_logprobs[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]
                
                # Forward Actor
                logits = self.policy.actor_net(batch_states)
                logits = logits.masked_fill(batch_masks == 0, -1e9)
                action_probs = nn.Softmax(dim=-1)(logits)
                dist = Categorical(action_probs)
                logprobs = dist.log_prob(batch_actions)
                dist_entropy = dist.entropy()
                
                # Forward Critic
                state_values = self.policy.critic_net(batch_states).squeeze()
                
                # Ratios
                ratios = torch.exp(logprobs - batch_logprobs)
                
                # Surrogate Loss
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1-self.config.eps_clip, 1+self.config.eps_clip) * batch_advantages
                
                # Total Loss
                loss = -torch.min(surr1, surr2) + 0.5*self.MseLoss(state_values, batch_returns) - 0.01*dist_entropy
                
                self.optimizer.zero_grad()
                loss.mean().backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()
                
        self.policy_old.load_state_dict(self.policy.state_dict())

    def save(self, path): torch.save(self.policy.state_dict(), path)
    def load(self, path):
        self.policy.load_state_dict(torch.load(path, map_location=self.config.device))
        self.policy_old.load_state_dict(self.policy.state_dict())

class Memory:
    def __init__(self):
        self.actions, self.states, self.masks, self.logprobs, self.rewards, self.is_terminals = [], [], [], [], [], []
    def clear(self): self.__init__()

class GreedyAgent:
    def __init__(self, policy: str):
        assert policy in ['accuracy', 'latency']
        self.policy = policy
        self.name = f"Greedy-{policy.capitalize()}"
    def act(self, state: np.ndarray, mask: np.ndarray, env: LLMEnv) -> int:
        available_indices = np.where(mask == 1)[0]
        if len(available_indices) == 0: return 0 
        best_action = available_indices[0]
        best_val = -float('inf') if self.policy == 'accuracy' else float('inf')
        req = env.waiting_queue[0]
        for idx in available_indices:
            if self.policy == 'accuracy':
                val = req.predicted_features[idx][2]
                if val > best_val: best_val, best_action = val, idx
            else:
                server = list(env.servers.values())[idx]
                s_st = server.get_state()
                # Latency metric: approx queue length + processing time
                # Simplified heuristic: just check queue length (s_st[2] + s_st[3])
                val = s_st[2] + s_st[3]
                if val < best_val: best_val, best_action = val, idx
        return best_action

class GreedySAAgent:
    def __init__(self, policy: str, config: CONFIG):
        self.policy = policy
        self.config = config
        self.name = f"Greedy-SAA-{policy.capitalize()}"
    def _get_robust_len(self, req, model_idx):
        mu, sigma = req.predicted_features[model_idx][0], req.predicted_features[model_idx][1]
        if sigma < 1e-6: return int(np.exp(mu))
        samples = np.random.lognormal(mu, sigma, self.config.saa_sample_count)
        return int(np.percentile(samples, self.config.saa_percentile))
    def act(self, state: np.ndarray, mask: np.ndarray, env: LLMEnv) -> int:
        req = env.waiting_queue[0]
        available_indices = np.where(mask == 1)[0]
        robust_indices = []
        for idx in available_indices:
            server = list(env.servers.values())[idx]
            p_len = req.prompt_len_dict[server.name]
            d_len = self._get_robust_len(req, idx)
            cp, cd = server.get_token_loads()
            if (cp+p_len <= server.max_prefill_tokens) and (cd+d_len <= server.max_decode_tokens):
                robust_indices.append(idx)
        final_candidates = robust_indices if robust_indices else available_indices
        if len(final_candidates) == 0: return 0
        best_action = final_candidates[0]
        best_val = -float('inf') if self.policy == 'accuracy' else float('inf')
        for idx in final_candidates:
            if self.policy == 'accuracy':
                val = req.predicted_features[idx][2]
                if val > best_val: best_val, best_action = val, idx
            else:
                server = list(env.servers.values())[idx]
                s_st = server.get_state()
                val = s_st[2] + s_st[3]
                if val < best_val: best_val, best_action = val, idx
        return best_action

# ==========================================
# 7. 训练与评测
# ==========================================

config = CONFIG()

def set_seeds(seed_val):
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed_val)

def run_evaluation_episode(env: LLMEnv, agent, eval_lambda: float, mode: str) -> Tuple[pd.DataFrame, int]:
    state, mask, done, _, _ = env.reset(mode=mode, eval_lambda=eval_lambda)
    invalid_count = 0
    with torch.no_grad():
        while not done:
            if np.all(state == 0): break
            if isinstance(agent, PPO):
                action = agent.act_deterministic(state, mask)
            else:
                action = agent.act(state, mask, env)
            next_state, next_mask, _, _, info = env.step(action)
            
            if not info['action_valid']:
                invalid_count += 1
                env.advance_time() 
                state, mask, done, _, _ = env.advance_until_decision_or_done()
            else:
                state = next_state
                if not done and not env.waiting_queue:
                    state, mask, done, _, _ = env.advance_until_decision_or_done()

    results = []
    for req in env.completed_requests:
        schedule_duration = req.schedule_end_time - req.schedule_start_time
        latency_total = req.decode_end_time - req.arrival_time
        latency_prediction = req.prediction_end_time - req.prediction_start_time
        
        results.append({
            "id": req.id, "lambda": eval_lambda, "assigned_model": req.assigned_model,
            "is_correct": req.is_correct, 
            "latency_total": latency_total, 
            "latency_prediction": latency_prediction,
            "latency_queue": req.schedule_end_time - req.arrival_time,
            "latency_schedule_decision": schedule_duration, 
            "latency_prefill": req.prefill_end_time - req.prefill_start_time,
            "latency_decode": req.decode_end_time - req.decode_start_time,
        })
    return pd.DataFrame(results), invalid_count

def train(**kwargs):
    for k, v in kwargs.items():
        if hasattr(config, k): setattr(config, k, v)
    set_seeds(config.seed)
    
    print("Pre-loading datasets...")
    train_data = load_dataset(os.path.join(config.data_dir, "train_set.pkl"))
    valid_data = load_dataset(os.path.join(config.data_dir, "valid_set.pkl"))
    test_data = load_dataset(os.path.join(config.data_dir, "test_set.pkl"))
    
    train_predictor = GroundTruthPredictor(config)
    env = LLMEnv(config, train_predictor, train_data, valid_data, test_data)
    
    env.fit_scaler(save_path=config.state_scaler_path)
    
    ppo_agent = PPO(env.state_dim, env.action_dim, config)
    memory = Memory()
    
    print("Start Training...")
    for i_episode in range(1, config.max_episodes + 1):
        state, mask, done, r_finish, r_hold = env.reset(mode='train')
        ep_reward = 0
        pbar = tqdm(total=config.max_requests_per_episode, desc=f"Ep {i_episode}", leave=False)
        
        while not done:
            if np.all(state == 0): break
            action, log_prob = ppo_agent.act(state, mask)
            _, _, r_dec, _, info = env.step(action)
            
            if not info['action_valid']:
                env.advance_time()
                next_state, next_mask, done, r_finish, r_hold = env.advance_until_decision_or_done()
            else:
                next_state, next_mask, done, r_finish, r_hold = env.advance_until_decision_or_done()
            
            reward = r_dec + r_finish + r_hold
            
            memory.states.append(state)
            memory.masks.append(mask)
            memory.actions.append(action)
            memory.logprobs.append(log_prob)
            memory.rewards.append(reward)
            memory.is_terminals.append(done)
            
            state = next_state
            mask = next_mask
            ep_reward += reward
            pbar.update(1)
            
            # [优化] 更频繁地更新
            if len(memory.states) >= config.update_timestep:
                ppo_agent.update(memory)
                memory.clear()
        
        pbar.close()
        if i_episode % 10 == 0:
            print(f"Episode {i_episode} \t Avg Reward: {ep_reward:.2f}")
            ppo_agent.save(os.path.join(config.out_path, f'{config.run_name}_ep{i_episode}.pth'))
            validate(ppo_agent, train_data, valid_data, test_data, env.state_scaler)

def validate(ppo_agent, train_data, valid_data, test_data, scaler):
    print("--- Validating ---")
    predictor = GroundTruthPredictor(config)
    env = LLMEnv(config, predictor, train_data, valid_data, test_data)
    env.state_scaler = scaler 
    env.is_scaler_fit = True
    
    agents = {
        "PPO": ppo_agent, 
        "Greedy-Acc": GreedyAgent('accuracy'), 
        "Greedy-Lat": GreedyAgent('latency'),
        "Greedy-SAA-Acc": GreedySAAgent('accuracy', config),
        "Greedy-SAA-Lat": GreedySAAgent('latency', config)
    }
    
    lam = 4.0 
    print(f"  Lambda = {lam}")
    print(f"  {'Agent':<22} | {'Latency':<8} | {'Acc':<8} | {'Queue':<8} | {'Invalid'} | {'Dist [S/M/L]':<15}")
    
    for name, agent in agents.items():
        df, inv = run_evaluation_episode(env, agent, lam, 'valid')
        if not df.empty:
            lat = df['latency_total'].mean()
            acc = df['is_correct'].mean()
            que = df['latency_queue'].mean()
            counts = df['assigned_model'].value_counts()
            dist_str = f"[{counts.get(MODEL_LIST[0],0)}/{counts.get(MODEL_LIST[1],0)}/{counts.get(MODEL_LIST[2],0)}]"
            print(f"  {name:<22} | {lat:<8.4f} | {acc:<8.2%} | {que:<8.4f} | {inv:<7} | {dist_str:<15}")
    print("------------------------------------------------")

def test(model_path, **kwargs):
    for k, v in kwargs.items():
        if hasattr(config, k): setattr(config, k, v)
    set_seeds(config.seed)
    train_data = load_dataset(os.path.join(config.data_dir, "train_set.pkl"))
    valid_data = load_dataset(os.path.join(config.data_dir, "valid_set.pkl"))
    test_data = load_dataset(os.path.join(config.data_dir, "test_set.pkl"))
    
    try:
        predictors = {
            "GroundTruth": GroundTruthPredictor(config),
            "DeBERTa": DeBERTaPredictor(config),
            "TFIDF+Ridge": MLPredictor(config)
        }
    except Exception as e:
        print(f"Fatal Error during predictor initialization: {e}")
        return

    ppo_agent = PPO(
        (NUM_METRICS * NUM_MODELS) + (4 * NUM_MODELS) + 1, 
        NUM_MODELS, 
        config
    )
    if model_path:
        print(f"Loading PPO model from {model_path}")
        ppo_agent.policy.load_state_dict(torch.load(model_path, map_location=config.device))
    else:
        print("Warning: No model path provided, PPO using random weights.")

    agents = {
        "PPO": ppo_agent, 
        "Greedy-Acc": GreedyAgent('accuracy'), 
        "Greedy-Lat": GreedyAgent('latency'),
        "Greedy-SAA-Acc": GreedySAAgent('accuracy', config),
        "Greedy-SAA-Lat": GreedySAAgent('latency', config)
    }

    print("--- Testing on Test Set ---")
    all_results_df = pd.DataFrame()
    test_invalid_counts = {}
    TABLE_WIDTH = 155

    with torch.no_grad():
        for pred_name, predictor in predictors.items():
            print("\n" + "*"*40)
            print(f"  EXECUTING WITH PREDICTOR: [{pred_name}]")
            print("*"*40)
            
            env = LLMEnv(config, predictor, train_data, valid_data, test_data, use_real_latency=True)
            env.load_scaler(config.state_scaler_path)
            
            for lam in config.eval_lambdas:
                print(f"    Testing at lambda = {lam:.1f} req/s...")
                for agent_name, agent in agents.items():
                    df_results, invalid_actions = run_evaluation_episode(env, agent, eval_lambda=lam, mode='test')
                    
                    if not df_results.empty:
                        df_results['agent_name'] = agent_name
                        df_results['predictor_name'] = pred_name
                        all_results_df = pd.concat([all_results_df, df_results], ignore_index=True)
                        test_invalid_counts[(pred_name, lam, agent_name)] = invalid_actions

    if not all_results_df.empty:
        save_file = os.path.join(config.out_path, "test_results_detailed_3way.pkl")
        all_results_df.to_pickle(save_file)
        
        print("\n" + "="*TABLE_WIDTH)
        print("--- Final Test Summary (Predictor Comparison) ---")
        header = (f"{'Predictor':<14} | {'Lambda':<8} | {'Agent':<22} | {'Avg Latency (s)':<18} | {'Avg Accuracy':<15} | "
                  f"{'Avg Queue (s)':<15} | {'Avg Pred Lat(s)':<15} | {'Distribution (S/M/L)':<22} | {'Invalid Act.':<12}")
        print(header)
        print("-" * TABLE_WIDTH)
        
        for pred_name in predictors.keys():
            for lam in config.eval_lambdas:
                for agent_name in agents.keys():
                    
                    lam_df = all_results_df[
                        (all_results_df['predictor_name'] == pred_name) &
                        (all_results_df['lambda'] == lam) & 
                        (all_results_df['agent_name'] == agent_name)
                    ]
                    
                    if not lam_df.empty:
                        lat = lam_df['latency_total'].mean()
                        acc = lam_df['is_correct'].mean()
                        q_lat = lam_df['latency_queue'].mean()
                        pred_lat = lam_df['latency_prediction'].mean()
                        model_counts = lam_df['assigned_model'].value_counts().reindex(MODEL_LIST, fill_value=0)
                        dist = f"[{model_counts[MODEL_LIST[0]]}/{model_counts[MODEL_LIST[1]]}/{model_counts[MODEL_LIST[2]]}]"
                        invalid = test_invalid_counts.get((pred_name, lam, agent_name), 0)
                        
                        print(f"{pred_name:<14} | {lam:<8.1f} | {agent_name:<22} | {lat:<18.4f} | {acc:<15.2%} | "
                              f"{q_lat:<15.4f} | {pred_lat:<15.4f} | {dist:<22} | {invalid:<12}")
                if lam != config.eval_lambdas[-1]:
                    print("-" * TABLE_WIDTH)
            print("=" * TABLE_WIDTH)

        print(f"\nOverall results saved to {save_file}")
    else:
        print("Test failed: 0 completed requests.")


if __name__ == "__main__":
    fire.Fire({
        "train": train,
        "test": test
    })