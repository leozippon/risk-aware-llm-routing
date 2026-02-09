"""
Experience replay buffer
"""
import random
import numpy as np
import torch
from collections import deque
from typing import Tuple, List, Optional


class SumTree:
    """Sum Tree for prioritized sampling"""
    
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write_idx = 0
        self.size = 0
        
    def _propagate(self, idx: int, change: float):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)
            
    def _retrieve(self, idx: int, s: float) -> int:
        left = 2 * idx + 1
        right = left + 1
        
        if left >= len(self.tree):
            return idx
            
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])
            
    def total(self) -> float:
        return self.tree[0]
        
    def add(self, priority: float, data):
        idx = self.write_idx + self.capacity - 1
        self.data[self.write_idx] = data
        self.update(idx, priority)
        
        self.write_idx = (self.write_idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        
    def update(self, idx: int, priority: float):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)
        
    def get(self, s: float):
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]


class NStepBuffer:
    """N-step return buffer"""
    
    def __init__(self, n_step: int, gamma: float):
        self.n_step = n_step
        self.gamma = gamma
        self.buffer = deque(maxlen=n_step)
        
    def push(self, state, mask, action, reward):
        self.buffer.append((state, mask, action, reward))
        
    def get(self, next_state, next_mask, done) -> Optional[Tuple]:
        if len(self.buffer) < self.n_step:
            return None
            
        R = 0
        for i, (_, _, _, r) in enumerate(reversed(list(self.buffer))):
            R = r + self.gamma * R
            
        state, mask, action, _ = self.buffer[0]
        return (state, mask, action, R, next_state, next_mask, done)
        
    def clear(self):
        self.buffer.clear()


class PrioritizedReplayBuffer:
    """Prioritized experience replay buffer"""
    
    def __init__(
        self, 
        capacity: int,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_end: float = 1.0,
        beta_frames: int = 100000,
        eps: float = 1e-6,
        n_step: int = 3,
        gamma: float = 0.99
    ):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_frames = beta_frames
        self.eps = eps
        self.frame = 0
        self.max_priority = 1.0
        
        self.n_step = n_step
        self.gamma = gamma
        self.n_step_buffer = NStepBuffer(n_step, gamma)
        
    def _get_beta(self) -> float:
        return min(self.beta_end, self.beta_start + (self.beta_end - self.beta_start) * self.frame / self.beta_frames)
        
    def push(self, state, mask, action, reward, next_state, next_mask, done):
        self.n_step_buffer.push(state, mask, action, reward)
        
        transition = self.n_step_buffer.get(next_state, next_mask, done)
        if transition is not None:
            priority = self.max_priority ** self.alpha
            self.tree.add(priority, transition)
            
        if done:
            self.n_step_buffer.clear()
            
    def sample(self, batch_size: int):
        self.frame += 1
        beta = self._get_beta()
        
        batch = []
        indices = []
        priorities = []
        segment = self.tree.total() / batch_size
        
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            idx, priority, data = self.tree.get(s)
            batch.append(data)
            indices.append(idx)
            priorities.append(priority)
            
        sampling_probs = np.array(priorities) / self.tree.total()
        weights = (self.tree.size * sampling_probs) ** (-beta)
        weights = weights / weights.max()
        
        state, mask, action, reward, next_state, next_mask, done = zip(*batch)
        return (state, mask, action, reward, next_state, next_mask, done), indices, torch.FloatTensor(weights)
        
    def update_priorities(self, indices: List[int], td_errors: np.ndarray):
        for idx, td_error in zip(indices, td_errors):
            priority = (abs(td_error) + self.eps) ** self.alpha
            self.max_priority = max(self.max_priority, priority)
            self.tree.update(idx, priority)
            
    def __len__(self) -> int:
        return self.tree.size


class SimpleReplayBuffer:
    """Simple experience replay buffer"""
    
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
        
    def push(self, state, mask, action, reward, next_state, next_mask, done):
        self.buffer.append((state, mask, action, reward, next_state, next_mask, done))
        
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        state, mask, action, reward, next_state, next_mask, done = zip(*batch)
        weights = torch.ones(batch_size)
        return (state, mask, action, reward, next_state, next_mask, done), None, weights
        
    def __len__(self) -> int:
        return len(self.buffer)
