"""
Scheduling Agent Module (V2.2 - Aggressive Score Optimization)
Added SAA Agent (Sample Average Approximation)
"""
import random
import numpy as np
import torch
import torch.optim as optim
from typing import Optional

from .config import Config, MODEL_LIST, NUM_MODELS
from .models import DuelingIQNNetwork
from .buffer import PrioritizedReplayBuffer


class IQNAgent:
    """IQN reinforcement learning agent"""
    
    def __init__(self, state_dim: int, action_dim: int, config: Config):
        self.config = config
        self.action_dim = action_dim
        self.device = config.device
        self.state_dim = state_dim
        
        self.policy_net = DuelingIQNNetwork(state_dim, action_dim, config).to(self.device)
        self.target_net = DuelingIQNNetwork(state_dim, action_dim, config).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        weight_decay = getattr(config, 'weight_decay', 1.5e-5)
        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=config.lr,
            weight_decay=weight_decay
        )
        
        def lr_lambda(step):
            if step < config.warmup_episodes:
                return step / max(1, config.warmup_episodes)
            progress = (step - config.warmup_episodes) / max(1, config.max_episodes - config.warmup_episodes)
            return max(config.lr_min / config.lr, 0.5 * (1 + np.cos(np.pi * progress)))
        
        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        
        self.memory = PrioritizedReplayBuffer(
            config.buffer_size,
            n_step=config.n_step,
            gamma=config.gamma
        )
        
        self.steps_done = 0
        self.update_count = 0
        self.losses = []
        
        self.cvar_eta_start = config.cvar_eta
        self.cvar_eta_end = min(0.45, config.cvar_eta * 2.5)

    def _get_cvar_eta(self) -> float:
        progress = min(1.0, self.steps_done / (self.config.eps_decay * 2))
        return self.cvar_eta_start + (self.cvar_eta_end - self.cvar_eta_start) * progress

    def act(self, state: np.ndarray, mask: np.ndarray, training: bool = True) -> int:
        valid_actions = np.where(mask == 1)[0]
        if len(valid_actions) == 0:
            return 0
        
        was_training = self.policy_net.training
        if training:
            self.policy_net.train()
            self.policy_net.reset_noise()
            self.steps_done += 1
        else:
            self.policy_net.eval()
        
        try:
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                mask_t = torch.BoolTensor(mask).unsqueeze(0).to(self.device)
                
                num_quantiles = 64 if not training else 32
                quantiles, _ = self.policy_net(state_t, num_quantiles=num_quantiles)
                
                eta = self._get_cvar_eta() if training else self.config.cvar_eta
                k = max(1, int(num_quantiles * eta))
                sorted_quantiles, _ = torch.sort(quantiles, dim=1)
                worst_quantiles = sorted_quantiles[:, :k, :]
                q_values = worst_quantiles.mean(dim=1)
                
                q_values = q_values.masked_fill(~mask_t, -float('inf'))
                
                action = q_values.argmax(dim=1).item()
                return action
        finally:
            if was_training:
                self.policy_net.train()

    def update(self) -> Optional[float]:
        if len(self.memory) < self.config.batch_size:
            return None
        
        self.policy_net.train()
        self.policy_net.reset_noise()
        self.target_net.reset_noise()
        
        (state, mask, action, reward, next_state, next_mask, done), indices, weights = \
            self.memory.sample(self.config.batch_size)
        
        state = torch.FloatTensor(np.array(state)).to(self.device)
        mask_t = torch.BoolTensor(np.array(mask)).to(self.device)
        action = torch.LongTensor(action).unsqueeze(1).to(self.device)
        reward = torch.FloatTensor(reward).unsqueeze(1).to(self.device)
        next_state = torch.FloatTensor(np.array(next_state)).to(self.device)
        next_mask = torch.BoolTensor(np.array(next_mask)).to(self.device)
        done = torch.FloatTensor(done).unsqueeze(1).to(self.device)
        weights = weights.to(self.device)
        
        gamma_n = self.config.gamma ** self.config.n_step
        
        num_quantiles = 32
        quantiles, taus = self.policy_net(state, num_quantiles=num_quantiles)
        current_quantiles = quantiles.gather(
            2, action.unsqueeze(1).expand(-1, num_quantiles, 1)
        ).squeeze(2)
        
        with torch.no_grad():
            next_q, _ = self.policy_net(next_state, num_quantiles=num_quantiles)
            next_q_mean = next_q.mean(dim=1)
            next_q_mean = next_q_mean.masked_fill(~next_mask, -float('inf'))
            next_action = next_q_mean.argmax(dim=1).unsqueeze(1)
            
            target_q, _ = self.target_net(next_state, num_quantiles=num_quantiles)
            target_quantiles = target_q.gather(
                2, next_action.unsqueeze(1).expand(-1, num_quantiles, 1)
            ).squeeze(2)
            
            target = reward + gamma_n * (1 - done) * target_quantiles
        
        u = target.unsqueeze(1) - current_quantiles.unsqueeze(2)
        huber_loss = torch.where(torch.abs(u) < 1.0, 0.5 * u**2, torch.abs(u) - 0.5)
        tau_weight = torch.abs(taus - (u < 0).float())
        element_loss = (tau_weight * huber_loss).mean(dim=2).mean(dim=1)
        
        loss = (element_loss * weights).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.config.max_grad_norm)
        self.optimizer.step()
        
        td_errors = element_loss.detach().cpu().numpy()
        self.memory.update_priorities(indices, td_errors)
        
        self.losses.append(loss.item())
        self.update_count += 1
        
        if self.update_count % self.config.target_update_freq == 0:
            for target_param, param in zip(self.target_net.parameters(), self.policy_net.parameters()):
                target_param.data.copy_(
                    target_param.data * (1.0 - self.config.tau) + param.data * self.config.tau
                )
        
        return loss.item()

    def get_avg_loss(self, n: int = 100) -> float:
        if not self.losses:
            return 0.0
        return np.mean(self.losses[-n:])

    def save(self, path: str):
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'steps_done': self.steps_done,
            'update_count': self.update_count
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        if 'optimizer' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer'])
        if 'steps_done' in checkpoint:
            self.steps_done = checkpoint['steps_done']


# ==========================================
# Baseline Agents
# ==========================================

class GreedyAgent:
    def __init__(self, policy: str):
        assert policy in ['accuracy', 'latency']
        self.policy = policy
        self.name = f"Greedy-{policy.capitalize()}"
        
    def act(self, state: np.ndarray, mask: np.ndarray, env) -> int:
        available = np.where(mask == 1)[0]
        if len(available) == 0:
            return 0
        
        req = env.waiting_queue[0]
        best_action = available[0]
        best_val = -float('inf') if self.policy == 'accuracy' else float('inf')
        
        for idx in available:
            if self.policy == 'accuracy':
                val = req.predicted_features[idx][2]
                if val > best_val:
                    best_val, best_action = val, idx
            else:
                server = list(env.servers.values())[idx]
                val = server.get_load()
                if val < best_val:
                    best_val, best_action = val, idx
        
        return best_action


class GreedySAAAgent:
    """
    SAA (Sample Average Approximation) greedy agent
    Uses robust estimation to prevent capacity overflow
    """
    def __init__(self, policy: str, config: Config):
        self.policy = policy
        self.config = config
        self.name = f"SAA-{policy.capitalize()}"
        
    def _get_robust_len(self, req, model_idx):
        """Use SAA sampling for robust response length estimation"""
        mu = req.predicted_features[model_idx][0]
        sigma = req.predicted_features[model_idx][1]
        if sigma < 1e-6:
            return int(np.exp(mu))
        samples = np.random.lognormal(mu, sigma, self.config.saa_sample_count)
        return int(np.percentile(samples, self.config.saa_percentile))
        
    def act(self, state: np.ndarray, mask: np.ndarray, env) -> int:
        available = np.where(mask == 1)[0]
        if len(available) == 0:
            return 0
        
        req = env.waiting_queue[0]
        
        # Filter candidates using robust capacity check
        robust_candidates = []
        for idx in available:
            server = list(env.servers.values())[idx]
            p_len = req.prompt_len_dict[server.name]
            d_len = self._get_robust_len(req, idx)
            cp, cd = server.get_token_loads()
            if (cp + p_len <= server.max_prefill_tokens) and (cd + d_len <= server.max_decode_tokens):
                robust_candidates.append(idx)
        
        final_candidates = robust_candidates if robust_candidates else available
        if len(final_candidates) == 0:
            return 0
        
        best_action = final_candidates[0]
        best_val = -float('inf') if self.policy == 'accuracy' else float('inf')
        
        for idx in final_candidates:
            if self.policy == 'accuracy':
                val = req.predicted_features[idx][2]
                if val > best_val:
                    best_val, best_action = val, idx
            else:
                server = list(env.servers.values())[idx]
                val = server.get_load()
                if val < best_val:
                    best_val, best_action = val, idx
        
        return best_action


class MyopicAgent:
    def __init__(self, alpha: float = 0.6):
        self.alpha = alpha
        self.name = "Myopic"
        
    def act(self, state: np.ndarray, mask: np.ndarray, env) -> int:
        available = np.where(mask == 1)[0]
        if len(available) == 0:
            return 0
        
        req = env.waiting_queue[0]
        scores = []
        
        for idx in available:
            accuracy = req.predicted_features[idx][2]
            server = list(env.servers.values())[idx]
            queue_delay = server.get_load()
            mu = req.predicted_features[idx][0]
            sigma = req.predicted_features[idx][1]
            expected_time = np.exp(mu + sigma**2 / 2) / 100
            total_latency = min(1.0, (queue_delay + expected_time) / 10.0)
            score = self.alpha * accuracy - (1 - self.alpha) * total_latency
            scores.append((idx, score))
        
        return max(scores, key=lambda x: x[1])[0]


class MaxWeightAgent:
    def __init__(self):
        self.name = "MaxWeight"
        
    def act(self, state: np.ndarray, mask: np.ndarray, env) -> int:
        available = np.where(mask == 1)[0]
        if len(available) == 0:
            return 0
        
        req = env.waiting_queue[0]
        scores = []
        
        for idx in available:
            accuracy = req.predicted_features[idx][2]
            server = list(env.servers.values())[idx]
            remaining = 1.0 - server.get_load()
            mu = req.predicted_features[idx][0]
            sigma = req.predicted_features[idx][1]
            expected_latency = np.exp(mu + sigma**2 / 2) / 100 + 0.01
            score = accuracy * remaining / expected_latency
            scores.append((idx, score))
        
        return max(scores, key=lambda x: x[1])[0]


class WhittleIndexAgent:
    def __init__(self, gamma: float = 0.9):
        self.gamma = gamma
        self.name = "Whittle"
        
    def act(self, state: np.ndarray, mask: np.ndarray, env) -> int:
        available = np.where(mask == 1)[0]
        if len(available) == 0:
            return 0
        
        req = env.waiting_queue[0]
        indices = []
        
        for idx in available:
            immediate_reward = req.predicted_features[idx][2]
            server = list(env.servers.values())[idx]
            capacity_ratio = 1.0 - server.get_load()
            future_value = capacity_ratio
            mu = req.predicted_features[idx][0]
            sigma = req.predicted_features[idx][1]
            latency_cost = np.exp(mu + sigma**2 / 2) / 100 + server.get_load()
            W_j = (immediate_reward + self.gamma * future_value) / (1 + latency_cost)
            indices.append((idx, W_j))
        
        return max(indices, key=lambda x: x[1])[0]


class CMuRuleAgent:
    def __init__(self):
        self.name = "cμ-rule"
        
    def act(self, state: np.ndarray, mask: np.ndarray, env) -> int:
        available = np.where(mask == 1)[0]
        if len(available) == 0:
            return 0
        
        req = env.waiting_queue[0]
        scores = []
        
        for idx in available:
            c_j = req.predicted_features[idx][2]
            mu = req.predicted_features[idx][0]
            sigma = req.predicted_features[idx][1]
            processing_time = np.exp(mu + sigma**2 / 2) / 100
            server = list(env.servers.values())[idx]
            queue_delay = server.get_load() / 10
            total_time = processing_time + queue_delay + 0.01
            mu_j = 1.0 / total_time
            score = c_j * mu_j
            scores.append((idx, score))
        
        return max(scores, key=lambda x: x[1])[0]
