"""
Custom policy networks for SB3.

Phase 1 & 2 → MlpEmbeddingPolicy   (embedding + MLP)
Phase 3      → TransformerPolicy    (embedding + Transformer encoder + MLP head)
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from core.vocab import VOCAB_SIZE


class EmbeddingMlpExtractor(BaseFeaturesExtractor):
    """Embedding layer + 2-layer MLP. Input: (batch, seq_len) token ids."""

    def __init__(
        self,
        observation_space: spaces.Box,
        embed_dim: int = 32,
        hidden_dim: int = 128,
        features_dim: int = 128,
    ):
        super().__init__(observation_space, features_dim=features_dim)
        seq_len = observation_space.shape[0]
        self.embedding = nn.Embedding(VOCAB_SIZE, embed_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.embedding(obs.long()))


class TransformerExtractor(BaseFeaturesExtractor):
    """Embedding + Transformer encoder + mean-pool + linear head."""

    def __init__(
        self,
        observation_space: spaces.Box,
        embed_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_dim: int = 128,
        features_dim: int = 128,
    ):
        super().__init__(observation_space, features_dim=features_dim)
        seq_len = observation_space.shape[0]
        self.embedding   = nn.Embedding(VOCAB_SIZE, embed_dim, padding_idx=0)
        self.pos_enc     = _PositionalEncoding(embed_dim, max_len=seq_len)
        encoder_layer    = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=ff_dim,
            batch_first=True, dropout=0.0, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head        = nn.Linear(embed_dim, features_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        pad_mask = (obs == 0)
        x        = self.pos_enc(self.embedding(obs.long()))
        x        = self.transformer(x, src_key_padding_mask=pad_mask)
        lengths  = (~pad_mask).float().sum(dim=1, keepdim=True).clamp(min=1)
        x        = (x * (~pad_mask).unsqueeze(-1).float()).sum(dim=1) / lengths
        return torch.relu(self.head(x))


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class MlpEmbeddingPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("features_extractor_class", EmbeddingMlpExtractor)
        kwargs.setdefault("features_extractor_kwargs",
                          {"embed_dim": 32, "hidden_dim": 128, "features_dim": 128})
        kwargs.setdefault("net_arch", dict(pi=[], vf=[]))
        super().__init__(*args, **kwargs)


class TransformerPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("features_extractor_class", TransformerExtractor)
        kwargs.setdefault("features_extractor_kwargs",
                          {"embed_dim": 64, "n_heads": 4, "n_layers": 2,
                           "ff_dim": 128, "features_dim": 128})
        kwargs.setdefault("net_arch", dict(pi=[], vf=[]))
        super().__init__(*args, **kwargs)
