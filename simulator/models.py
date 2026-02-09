"""
IQN Neural Network Models (V2.1 - Enhanced Regularization)
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config


class NoisyLinear(nn.Module):
    """Noisy Linear Layer for exploration"""
    
    def __init__(self, in_features: int, out_features: int, sigma_init: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sigma_init = sigma_init
        
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))
        
        self.reset_parameters()
        self.reset_noise()
    
    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.sigma_init / math.sqrt(self.in_features))
        self.bias_sigma.data.fill_(self.sigma_init / math.sqrt(self.out_features))
    
    def _scale_noise(self, size: int) -> torch.Tensor:
        x = torch.randn(size, device=self.weight_mu.device)
        return x.sign().mul(x.abs().sqrt())
    
    def reset_noise(self):
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(x, weight, bias)


class ResidualBlock(nn.Module):
    """Residual block with enhanced regularization"""
    
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.block(x))


class DuelingIQNNetwork(nn.Module):
    """Dueling IQN Network (V2.1 - Enhanced Regularization)"""
    
    def __init__(self, state_dim: int, action_dim: int, config: Config):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.n_embedding = config.n_embedding
        self.n_cos = config.n_cos
        hidden_dim = config.hidden_dim
        dropout = getattr(config, 'dropout_rate', 0.15)
        
        # Shared feature encoder
        self.feature_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            ResidualBlock(hidden_dim, dropout=dropout),
            ResidualBlock(hidden_dim, dropout=dropout),
        )
        
        self.feature_to_embed = nn.Linear(hidden_dim, self.n_embedding)
        
        # Cosine embedding
        self.cos_embedding = nn.Sequential(
            nn.Linear(self.n_cos, self.n_embedding),
            nn.LayerNorm(self.n_embedding),
            nn.ReLU(),
            nn.Linear(self.n_embedding, self.n_embedding),
            nn.ReLU()
        )
        
        # Value stream
        self.value_stream = nn.Sequential(
            NoisyLinear(self.n_embedding, hidden_dim // 2),
            nn.ReLU(),
            NoisyLinear(hidden_dim // 2, 1)
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            NoisyLinear(self.n_embedding, hidden_dim // 2),
            nn.ReLU(),
            NoisyLinear(hidden_dim // 2, action_dim)
        )
        
        self.register_buffer(
            'pis',
            torch.FloatTensor([np.pi * i for i in range(1, self.n_cos + 1)]).view(1, 1, self.n_cos)
        )
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear) and not isinstance(m, NoisyLinear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def reset_noise(self):
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.reset_noise()

    def forward(self, state: torch.Tensor, num_quantiles: int = None, taus: torch.Tensor = None):
        batch_size = state.shape[0]
        
        features = self.feature_encoder(state)
        state_emb = self.feature_to_embed(features)
        state_emb = state_emb.unsqueeze(1)
        
        if taus is None:
            taus = torch.rand(batch_size, num_quantiles, 1).to(state.device)
        
        cos_tau = torch.cos(taus * self.pis.to(state.device))
        tau_emb = self.cos_embedding(cos_tau)
        
        emb = state_emb + tau_emb
        
        value = self.value_stream(emb)
        advantage = self.advantage_stream(emb)
        
        quantiles = value + advantage - advantage.mean(dim=2, keepdim=True)
        
        return quantiles, taus
