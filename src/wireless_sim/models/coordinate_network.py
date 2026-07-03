"""Physics-aware coordinate network for indoor propagation regression."""

from __future__ import annotations

import torch
from torch import nn


class FourierCoordinateEmbedding(nn.Module):
    """Sinusoidal coordinate embedding for AP/RX positions and deltas."""

    def __init__(self, coordinate_dim: int, num_frequencies: int = 8) -> None:
        super().__init__()
        if coordinate_dim <= 0:
            raise ValueError("coordinate_dim must be positive.")
        frequencies = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.coordinate_dim = coordinate_dim

    @property
    def output_dim(self) -> int:
        return self.coordinate_dim * (1 + 2 * int(self.frequencies.numel()))

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        scaled = coordinates.unsqueeze(-1) * self.frequencies
        encoded = [coordinates, torch.sin(scaled).flatten(start_dim=1), torch.cos(scaled).flatten(start_dim=1)]
        return torch.cat(encoded, dim=-1)


class ResidualBlock(nn.Module):
    """LayerNorm/GELU residual MLP block."""

    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.layers(inputs)


class PhysicsAwareCoordinateNetwork(nn.Module):
    """Coordinate neural surrogate for ``f(AP, receiver, physics) -> RSSI``.

    The model keeps coordinate representation learning separate from engineered
    propagation features, then fuses them through residual blocks and a small
    self-attention layer.  This mirrors the research direction: the floorplan is
    a preprocessing prior, while inference is pure function approximation.
    """

    def __init__(
        self,
        *,
        coordinate_dim: int,
        physics_dim: int,
        hidden_dim: int = 256,
        num_frequencies: int = 8,
        num_residual_blocks: int = 4,
        attention_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if physics_dim <= 0:
            raise ValueError("physics_dim must be positive.")
        if hidden_dim % attention_heads != 0:
            raise ValueError("hidden_dim must be divisible by attention_heads.")

        self.embedding = FourierCoordinateEmbedding(coordinate_dim, num_frequencies)
        self.coordinate_encoder = nn.Sequential(
            nn.Linear(self.embedding.output_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.physics_encoder = nn.Sequential(
            nn.Linear(physics_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_residual_blocks)]
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, coordinates: torch.Tensor, physics_features: torch.Tensor) -> torch.Tensor:
        """Predict RSSI from coordinate and physics feature tensors."""

        coord_latent = self.coordinate_encoder(self.embedding(coordinates))
        physics_latent = self.physics_encoder(physics_features)
        fused = self.fusion(torch.cat([coord_latent, physics_latent], dim=-1))
        fused = self.blocks(fused)
        attended, _ = self.attention(fused.unsqueeze(1), fused.unsqueeze(1), fused.unsqueeze(1))
        return self.head(attended.squeeze(1)).squeeze(-1)
