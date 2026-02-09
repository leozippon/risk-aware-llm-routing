"""
LLM server simulation
"""
from typing import List, Tuple
import numpy as np
from transformers import AutoTokenizer

from .config import Config, SERVICE_DURATIONS, MODEL_MAP
from .request import Request, RequestStatus


class LLMServer:
    """Simulated LLM server"""
    
    def __init__(self, model_name: str, config: Config, tokenizer_path: str):
        self.name = model_name
        self.config = config
        self.prefill_queue: List[Request] = []
        self.decode_queue: List[Request] = []
        self.funcs = SERVICE_DURATIONS.get(model_name)
        
        # Read model-specific capacity config (1.5B:3B:7B ~ 18:14:9)
        if hasattr(config, 'model_capacity') and model_name in config.model_capacity:
            cap = config.model_capacity[model_name]
            self.max_prefill_tokens = cap['prefill']
            self.max_decode_tokens = cap['decode']
        else:
            self.max_prefill_tokens = config.max_prefill_tokens
            self.max_decode_tokens = config.max_decode_tokens
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        except Exception:
            self.tokenizer = None

    def tokenize(self, text: str) -> int:
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            return max(1, int(len(text) / 3.5))

    def get_token_loads(self) -> Tuple[int, int]:
        prefill_load = sum(r.prompt_len for r in self.prefill_queue)
        decode_load = sum(r.actual_response_len for r in self.decode_queue)
        return prefill_load, decode_load

    def can_accept(self, req: Request) -> bool:
        prompt_len = req.prompt_len_dict.get(self.name, 0)
        if req.predicted_features is None:
            return False
        
        pred_log_mean = req.predicted_features[MODEL_MAP[self.name]][0]
        pred_log_std = req.predicted_features[MODEL_MAP[self.name]][1]
        estimated_decode_len = int(np.exp(pred_log_mean + 0.5 * pred_log_std))
        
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
        
        # Prefill phase
        batch_size_p = len(self.prefill_queue)
        completed_prefill = []
        
        if batch_size_p > 0:
            avg_prompt_len = sum(r.prompt_len for r in self.prefill_queue) / batch_size_p
            prefill_duration = self.funcs[0](batch_size_p, avg_prompt_len)
            prefill_duration = max(0.001, prefill_duration)
            progress_delta = interval / prefill_duration
            
            for req in self.prefill_queue:
                req.prefill_progress_pct += progress_delta
                if req.prefill_progress_pct >= 1.0:
                    completed_prefill.append(req)

            for req in completed_prefill:
                req.status = RequestStatus.DECODING
                req.prefill_end_time = global_time
                req.decode_start_time = global_time
                self.prefill_queue.remove(req)
                self.decode_queue.append(req)

        # Decode phase
        batch_size_d = len(self.decode_queue)
        completed_decode = []
        
        if batch_size_d > 0:
            current_lens = []
            for r in self.decode_queue:
                current_generated = r.actual_response_len * min(1.0, r.decode_progress_pct)
                current_lens.append(r.prompt_len + current_generated)
            
            avg_total_len = sum(current_lens) / batch_size_d
            t_curr = self.funcs[1](batch_size_d, avg_total_len)
            t_next = self.funcs[1](batch_size_d, avg_total_len + 1.0)
            marginal_time_per_token = max(0.0001, t_next - t_curr)
            decode_speed_tps = 1.0 / marginal_time_per_token
            tokens_generated = decode_speed_tps * interval
            
            for req in self.decode_queue:
                if req.actual_response_len > 0:
                    pct_gain = tokens_generated / req.actual_response_len
                else:
                    pct_gain = 1.0
                
                req.decode_progress_pct += pct_gain
                
                if req.decode_progress_pct >= 1.0:
                    completed_decode.append(req)

            for req in completed_decode:
                req.status = RequestStatus.COMPLETED
                req.decode_end_time = global_time
                self.decode_queue.remove(req)
                finished_reqs.append(req)
                
        return finished_reqs

    def get_state(self) -> List[float]:
        """Return normalized server state"""
        prefill_load, decode_load = self.get_token_loads()
        prefill_pct = min(1.0, prefill_load / self.max_prefill_tokens)
        decode_pct = min(1.0, decode_load / self.max_decode_tokens)
        return [
            len(self.prefill_queue) / 50.0,  # Normalized queue length
            len(self.decode_queue) / 50.0,
            prefill_pct,
            decode_pct
        ]

    def get_load(self) -> float:
        """Return total load ratio [0, 1]"""
        state = self.get_state()
        return (state[2] + state[3]) / 2.0
