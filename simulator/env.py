"""
LLM Scheduling Environment (V2.17 - Mixed Predictor Training)

Key improvements:
- Randomly select different predictors (GT/DeBERTa/TFIDF) during training
- Let IQN directly learn to adapt to real predictor error patterns
- Combine curriculum learning to gradually increase non-GT predictor ratio
"""
import os
import random
import time
import pickle
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional, Dict
from sklearn.preprocessing import StandardScaler

from .config import Config, MODEL_LIST, MODEL_MAP, NUM_MODELS, NUM_METRICS, MODEL_TOKENIZER_MAP
from .request import Request, RequestStatus
from .server import LLMServer
from .predictor import BasePredictor, GroundTruthPredictor, DeBERTaPredictor, MLPredictor


class LLMEnv:
    """LLM Request Scheduling Environment (V2.17 - Mixed Predictor Training)"""
    
    def __init__(
        self, 
        config: Config, 
        predictor: BasePredictor,
        train_data: List[Request],
        valid_data: List[Request],
        test_data: List[Request],
        use_real_latency: bool = False
    ):
        self.config = config
        self.predictor = predictor
        self.train_data = train_data
        self.valid_data = valid_data
        self.test_data = test_data
        self.servers = {
            name: LLMServer(name, config, MODEL_TOKENIZER_MAP[name]) 
            for name in MODEL_LIST
        }
        
        # V2.7: state dimension includes confidence feature
        base_state_dim = (NUM_METRICS * NUM_MODELS) + (4 * NUM_MODELS) + 1
        if config.include_confidence_in_state:
            self.state_dim = base_state_dim + 1  # +1 for confidence
        else:
            self.state_dim = base_state_dim
        self.action_dim = NUM_MODELS
        
        self.state_scaler = StandardScaler()
        self.is_scaler_fit = False
        self.use_real_latency = use_real_latency
        
        # Predictor confidence
        self.predictor_confidence = config.predictor_confidence.get(predictor.name, 0.5)
        
        # Model usage statistics
        self.model_usage_counts = np.zeros(NUM_MODELS)
        self.total_requests = 0
        
        self.current_lambda = config.train_lambda_min
        
        # V2.17: mixed predictor
        self.training_progress = 0.0
        self.current_mode = 'train'
        self.active_predictor_name = predictor.name
        self.predictors = {"GroundTruth": predictor}  # Initial predictor
        self._predictors_loaded = False
        
        self._reset_simulation_state()
    
    def _load_all_predictors(self):
        """V2.17: Lazy-load all predictors"""
        if self._predictors_loaded:
            return
        
        if self.config.use_mixed_predictor:
            # Load GroundTruth (already available)
            if "GroundTruth" not in self.predictors:
                self.predictors["GroundTruth"] = GroundTruthPredictor(self.config)
            
            # Try to load DeBERTa
            try:
                self.predictors["DeBERTa"] = DeBERTaPredictor(self.config)
                print("  Loaded DeBERTa predictor for mixed training")
            except Exception as e:
                print(f"  Warning: Could not load DeBERTa: {e}")
            
            # Try to load TFIDF
            try:
                self.predictors["TFIDF"] = MLPredictor(self.config)
                print("  Loaded TFIDF predictor for mixed training")
            except Exception as e:
                print(f"  Warning: Could not load TFIDF: {e}")
        
        self._predictors_loaded = True
    
    def set_training_progress(self, progress: float):
        """V2.17 core: set training progress"""
        self.training_progress = progress
    
    def select_predictor_for_episode(self):
        """V2.17 core: select predictor for current episode"""
        if not self.config.use_mixed_predictor:
            return
        
        self._load_all_predictors()
        
        # Get base probabilities
        probs = dict(self.config.predictor_probs)
        
        # Curriculum learning adjustment
        if self.config.mixed_curriculum:
            gt_bonus = 0.0
            for start, end, bonus in self.config.curriculum_stages:
                if start <= self.training_progress < end:
                    gt_bonus = bonus
                    break
            probs["GroundTruth"] = probs.get("GroundTruth", 0.4) + gt_bonus
        
        # Filter to only loaded predictors
        available = [k for k in probs.keys() if k in self.predictors]
        weights = [probs[k] for k in available]
        total = sum(weights)
        weights = [w / total for w in weights]
        
        # Random selection
        self.active_predictor_name = np.random.choice(available, p=weights)
        self.predictor = self.predictors[self.active_predictor_name]
        self.predictor_confidence = self.config.predictor_confidence.get(
            self.active_predictor_name, 0.5
        )

    def _reset_simulation_state(self):
        self.global_time = 0.0
        self.prediction_queue: List[Request] = []
        self.waiting_queue: List[Request] = []
        self.all_requests_in_episode: List[Tuple[float, Request]] = []
        self.next_arrival_idx = 0
        self.completed_requests: List[Request] = []
        
        for s in self.servers.values():
            s.prefill_queue = []
            s.decode_queue = []
        
        self.model_usage_counts = np.zeros(NUM_MODELS)
        self.total_requests = 0

    def fit_scaler(self, save_path: Optional[str] = None):
        print("Fitting State Scaler...")
        self.reset(mode='train', eval_lambda=6.0)
        states = []
        
        for _ in range(2000):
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
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                with open(save_path, 'wb') as f:
                    pickle.dump(self.state_scaler, f)
        
        self._reset_simulation_state()

    def load_scaler(self, load_path: str):
        try:
            with open(load_path, 'rb') as f:
                self.state_scaler = pickle.load(f)
            self.is_scaler_fit = True
        except FileNotFoundError:
            pass

    def _get_action_mask(self, req: Request) -> np.ndarray:
        mask = np.zeros(NUM_MODELS, dtype=np.float32)
        for i, name in enumerate(MODEL_LIST):
            if self.servers[name].can_accept(req):
                mask[i] = 1.0
        return mask

    def _tokenize_req(self, req: Request):
        if req.prompt_len_dict:
            return
        for name, server in self.servers.items():
            req.prompt_len_dict[name] = server.tokenize(req.raw_text)

    def _handle_arrivals(self):
        while (self.next_arrival_idx < len(self.all_requests_in_episode) and
               self.all_requests_in_episode[self.next_arrival_idx][0] <= self.global_time):
            arrival_time, req = self.all_requests_in_episode[self.next_arrival_idx]
            req.arrival_time = arrival_time
            req.prediction_start_time = self.global_time
            
            if self.use_real_latency:
                t_start = time.time()
                self.predictor.predict([req])
                t_end = time.time()
                real_latency = max(0.0001, t_end - t_start)
                req.prediction_end_time = self.global_time + real_latency
            else:
                req.prediction_end_time = self.global_time + self.predictor.latency
            
            self._tokenize_req(req)
            self.prediction_queue.append(req)
            self.next_arrival_idx += 1

    def _process_prediction_queue(self):
        ready = []
        self.prediction_queue.sort(key=lambda r: r.prediction_end_time)
        
        for req in self.prediction_queue:
            if self.global_time >= req.prediction_end_time:
                if req.predicted_features is None:
                    self.predictor.predict([req])
                req.schedule_start_time = self.global_time
                req.status = RequestStatus.WAITING_FOR_SCHEDULING
                self.waiting_queue.append(req)
                ready.append(req)
            else:
                break
        
        self.prediction_queue = [r for r in self.prediction_queue if r not in ready]

    def reset(
        self, 
        mode: str = 'train', 
        eval_lambda: Optional[float] = None,
        lambda_min: Optional[float] = None,
        lambda_max: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, bool, float, float]:
        self._reset_simulation_state()
        self.current_mode = mode  # V2.17: record current mode
        
        # V2.17: select predictor in training mode
        if mode == 'train' and self.config.use_mixed_predictor:
            self.select_predictor_for_episode()
        
        if mode == 'train':
            data_source = self.train_data
            num_requests = self.config.max_requests_per_episode
            lmin = lambda_min if lambda_min is not None else self.config.train_lambda_min
            lmax = lambda_max if lambda_max is not None else self.config.train_lambda_max
            
            if self.config.use_dynamic_lambda:
                self.current_lambda = random.uniform(lmin, lmax)
            else:
                self.current_lambda = (lmin + lmax) / 2
        else:
            data_source = self.valid_data if mode == 'valid' else self.test_data
            num_requests = len(data_source)
            self.current_lambda = eval_lambda if eval_lambda else self.config.eval_lambdas[0]
        
        if len(data_source) >= num_requests:
            start = random.randint(0, len(data_source) - num_requests)
            episode_data = data_source[start:start + num_requests]
        else:
            episode_data = data_source[:num_requests]
        
        current_time = 0.0
        for req in episode_data:
            new_req = Request(
                id=req.id,
                raw_text=req.raw_text,
                candidates_data=req.candidates_data
            )
            inter_arrival = random.expovariate(self.current_lambda)
            current_time += inter_arrival
            self.all_requests_in_episode.append((current_time, new_req))
        
        self._handle_arrivals()
        self._process_prediction_queue()
        
        state, mask, done, r_finish, r_hold = self.advance_until_decision_or_done()
        return state, mask, done, r_finish, r_hold

    def _compute_request_confidence(self, req: Request) -> float:
        """V2.7 core: compute prediction confidence for a request"""
        if self.config.confidence_source == "predictor_type":
            return self.predictor_confidence
        
        # Compute confidence based on prediction variance
        if req.predicted_features is not None:
            acc_values = req.predicted_features[:, 2]  # Accuracy column
            # Higher variance means lower confidence
            variance = np.var(acc_values)
            confidence = 1.0 / (1.0 + variance * 10)
            return np.clip(confidence, 0.1, 1.0)
        
        return self.predictor_confidence

    def _get_observation_raw(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.waiting_queue:
            return np.zeros(self.state_dim), np.zeros(self.action_dim)
        
        req = self.waiting_queue[0]
        if req.predicted_features is None:
            self.predictor.predict([req])
        
        # Request features
        req_feats = req.predicted_features.flatten()
        
        # Server states
        server_states = []
        for m in MODEL_LIST:
            server_states.extend(self.servers[m].get_state())
        
        # Queue state
        queue_state = [len(self.waiting_queue) / 100.0]
        
        # V2.7: add confidence feature
        if self.config.include_confidence_in_state:
            confidence = self._compute_request_confidence(req)
            confidence_state = [confidence]
            raw_state = np.concatenate([
                req_feats,
                np.array(server_states),
                np.array(queue_state),
                np.array(confidence_state)
            ])
        else:
            raw_state = np.concatenate([
                req_feats,
                np.array(server_states),
                np.array(queue_state)
            ])
        
        mask = self._get_action_mask(req)
        return raw_state, mask

    def _get_observation(self) -> Tuple[np.ndarray, np.ndarray]:
        raw_state, mask = self._get_observation_raw()
        if self.is_scaler_fit:
            state = self.state_scaler.transform(raw_state.reshape(1, -1)).flatten()
        else:
            state = raw_state
        return state, mask

    def _compute_reward(self, req: Request, action: int, server) -> float:
        """V2.7 core: uncertainty-aware reward computation"""
        stats = req.candidates_data.get(req.assigned_model)
        expected_acc = stats['accuracy']
        
        # Compute confidence
        confidence = self._compute_request_confidence(req)
        is_low_confidence = confidence < self.config.confidence_threshold
        
        # 1. Accuracy reward (adjusted by confidence)
        if is_low_confidence and self.config.use_uncertainty_aware:
            acc_scale = self.config.low_confidence_acc_scale
        else:
            acc_scale = 1.0
        r_acc = expected_acc * self.config.w_acc_correct * acc_scale
        
        # 2. Model quality reward
        r_quality = self.config.w_model_quality[action] * expected_acc
        
        # 3. Server load penalty
        server_load = server.get_load()
        r_queue = self.config.w_queue_penalty * server_load
        
        # 4. Capacity utilization reward
        remaining_capacity = 1.0 - server_load
        r_capacity = self.config.w_capacity_bonus * (remaining_capacity ** 0.6) * expected_acc
        
        # 5. Capacity warning penalty
        if server_load > self.config.capacity_warning_threshold:
            excess = server_load - self.config.capacity_warning_threshold
            r_warning = self.config.w_capacity_warning * (1 + excess * 6) * excess
        else:
            r_warning = 0.0
        
        # 6. Load balancing reward
        if self.total_requests > 0:
            usage_ratio = self.model_usage_counts / self.total_requests
            usage_ratio_safe = np.clip(usage_ratio, 1e-6, 1.0)
            entropy = -np.sum(usage_ratio_safe * np.log(usage_ratio_safe + 1e-10))
            max_entropy = np.log(NUM_MODELS)
            balance_ratio = entropy / max_entropy
            r_balance = self.config.w_load_balance * (balance_ratio - 0.42)
        else:
            r_balance = 0.0
        
        # 7. Speed reward
        r_speed = self.config.w_speed_bonus[action]
        
        # V2.7 core: conservative strategy reward for low confidence
        r_safe = 0.0
        if is_low_confidence and self.config.use_uncertainty_aware:
            # Reward selecting fast models (more conservative choice)
            if action == 0:  # 1.5B model is fastest
                r_safe = self.config.low_confidence_safe_bonus
            elif action == 1:  # 3B model
                r_safe = self.config.low_confidence_safe_bonus * 0.5
            # No extra reward for 7B model
        
        # Dynamic adjustment
        avg_load = np.mean([s.get_load() for s in self.servers.values()])
        if avg_load > 0.55:
            load_factor = 1.0 + (avg_load - 0.55) ** 1.5 * 4.0
            r_queue *= load_factor
            r_capacity *= load_factor * 1.4
            r_balance *= load_factor
            r_warning *= load_factor
        elif avg_load > 0.35:
            mid_factor = 1.0 + (avg_load - 0.35) * 1.5
            r_queue *= mid_factor
            r_capacity *= mid_factor
        else:
            low_factor = 1.0 + (0.35 - avg_load) * 0.8
            r_acc *= low_factor
            r_quality *= low_factor
        
        reward = (r_acc + r_quality + r_queue + r_capacity + r_warning + r_balance + r_speed + r_safe) * self.config.reward_scale
        return np.clip(reward, -self.config.reward_clip, self.config.reward_clip)

    def step(self, action: int) -> Tuple[np.ndarray, np.ndarray, float, bool, dict]:
        req = self.waiting_queue.pop(0)
        model_name = MODEL_LIST[action]
        server = self.servers[model_name]
        
        if not server.can_accept(req):
            self.waiting_queue.insert(0, req)
            return (
                self._get_observation()[0],
                self._get_observation()[1],
                self.config.w_invalid_action * self.config.reward_scale,
                False,
                {"action_valid": False}
            )
        
        req.schedule_end_time = self.global_time
        req.assigned_model = model_name
        stats = req.candidates_data.get(model_name)
        req.actual_response_len = max(1, int(np.random.lognormal(
            stats['log_response_len_mean'], stats['log_response_len_std']
        )))
        req.is_correct = np.random.binomial(1, stats['accuracy'])
        server.receive_request(req, self.global_time)
        
        self.model_usage_counts[action] += 1
        self.total_requests += 1
        
        reward = self._compute_reward(req, action, server)
        info = {"action_valid": True, "is_correct": req.is_correct, "model": action,
                "confidence": self._compute_request_confidence(req)}
        
        if self.waiting_queue and self.waiting_queue[0].predicted_features is None:
            self.predictor.predict([self.waiting_queue[0]])
        
        next_state, next_mask = self._get_observation()
        return next_state, next_mask, reward, False, info

    def advance_time(self) -> Tuple[float, float]:
        self.global_time += self.config.interval
        r_finish_total = 0.0
        
        for s in self.servers.values():
            completed = s.step(self.config.interval, self.global_time)
            for req in completed:
                latency = req.decode_end_time - req.arrival_time
                r_finish_total += self.config.w_latency * latency * self.config.reward_scale
            self.completed_requests.extend(completed)
        
        self._process_prediction_queue()
        self._handle_arrivals()
        
        total_in_system = len(self.waiting_queue) + len(self.prediction_queue)
        for s in self.servers.values():
            total_in_system += len(s.prefill_queue) + len(s.decode_queue)
        r_holding = -0.001 * total_in_system * self.config.reward_scale
        
        return r_finish_total, r_holding

    def advance_until_decision_or_done(self) -> Tuple[np.ndarray, np.ndarray, bool, float, float]:
        total_finish = 0.0
        total_holding = 0.0
        
        while True:
            all_empty = (
                not self.waiting_queue and 
                not self.prediction_queue and
                all(len(s.prefill_queue) == 0 and len(s.decode_queue) == 0 
                    for s in self.servers.values())
            )
            is_done = self.next_arrival_idx >= len(self.all_requests_in_episode) and all_empty
            
            if is_done:
                return np.zeros(self.state_dim), np.zeros(self.action_dim), True, total_finish, total_holding
            
            if self.waiting_queue:
                state, mask = self._get_observation()
                if np.sum(mask) > 0:
                    return state, mask, False, total_finish, total_holding
            
            rf, rh = self.advance_time()
            total_finish += rf
            total_holding += rh

    def get_metrics(self) -> Dict:
        if not self.completed_requests:
            return {}
        
        latencies = [r.decode_end_time - r.arrival_time for r in self.completed_requests]
        correct = sum(1 for r in self.completed_requests if r.is_correct)
        
        return {
            'accuracy': correct / len(self.completed_requests),
            'latency_avg': np.mean(latencies),
            'latency_p95': np.percentile(latencies, 95),
            'latency_p99': np.percentile(latencies, 99),
            'model_distribution': self.model_usage_counts.copy()
        }


def load_dataset(path: str, config: Config) -> List[Request]:
    full_path = os.path.join(config.data_dir, os.path.basename(path))
    print(f"Loading dataset from {full_path}...")
    
    df = pd.read_pickle(full_path)
    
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
        
        req = Request(
            id=str(req_id),
            raw_text=base_row['raw_text'],
            candidates_data=candidates_data
        )
        requests.append(req)
    
    random.shuffle(requests)
    print(f"Loaded {len(requests)} requests.")
    return requests
