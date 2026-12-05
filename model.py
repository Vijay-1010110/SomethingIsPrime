"""BlindPrimeEigenNet: strictly blind parallel-head architectures for prime digit prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Pre-norm residual MLP block with SiLU activation and dropout."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        return x + h


class IsolatedHead(nn.Module):
    """Completely isolated output head with zero cross-head communication."""

    def __init__(self, in_dim: int, out_dim: int, head_hidden_dim: int = 0):
        super().__init__()
        if head_hidden_dim > 0:
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, head_hidden_dim),
                nn.GELU(),
                nn.Linear(head_hidden_dim, out_dim),
            )
            self.proj = self.net[-1]
        else:
            self.net = nn.Linear(in_dim, out_dim)
            self.proj = self.net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BlindPrimeEigenNet(nn.Module):
    """Predicts prime digit length and every digit d_0..d_{D-1} independently from Phi(n)."""

    def __init__(
        self,
        in_features: int,
        base: int,
        d_max: int,
        mode: str = "spectral_probe",
        probe_hidden_dim: int = 0,
        hidden_dim: int = 512,
        num_res_blocks: int = 4,
        head_hidden_dim: int = 128,
        dropout: float = 0.1,
        use_wheel_exceptions: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.base = base
        self.d_max = d_max
        self.mode = mode
        self.probe_hidden_dim = probe_hidden_dim
        self.use_wheel_exceptions = use_wheel_exceptions

        if mode == "spectral_probe":
            if probe_hidden_dim > 0:
                self.trunk = nn.Sequential(
                    nn.Linear(in_features, probe_hidden_dim),
                    nn.LayerNorm(probe_hidden_dim),
                    nn.GELU(),
                )
                head_in_dim = probe_hidden_dim
            else:
                self.trunk = nn.Identity()
                head_in_dim = in_features
            per_head_hidden = 0
        elif mode == "deep_blind":
            layers: list[nn.Module] = [
                nn.Linear(in_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            ]
            for _ in range(num_res_blocks):
                layers.append(ResidualBlock(hidden_dim, dropout=dropout))
            layers.append(nn.LayerNorm(hidden_dim))
            self.trunk = nn.Sequential(*layers)
            head_in_dim = hidden_dim
            per_head_hidden = head_hidden_dim
        else:
            raise ValueError(f"Unknown mode '{mode}'. Expected 'spectral_probe' or 'deep_blind'.")

        self.length_head = IsolatedHead(head_in_dim, d_max, head_hidden_dim=per_head_hidden)
        self.digit_heads = nn.ModuleList(
            [IsolatedHead(head_in_dim, base, head_hidden_dim=per_head_hidden) for _ in range(d_max)]
        )
        if use_wheel_exceptions:
            self.wheel_slot_head = IsolatedHead(head_in_dim, 8, head_hidden_dim=per_head_hidden)
            self.exception_jump_head = IsolatedHead(head_in_dim, 5, head_hidden_dim=per_head_hidden)
            self.exception_drift_head = IsolatedHead(head_in_dim, 1, head_hidden_dim=per_head_hidden)

    def forward(self, phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning independent length logits and stacked per-digit logits."""
        h = self.trunk(phi)
        length_logits = self.length_head(h)
        digit_logits = torch.stack([head(h) for head in self.digit_heads], dim=1)
        return length_logits, digit_logits

    def forward_with_aux(
        self, phi: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass also returning auxiliary Base-30 wheel-exception heads when enabled."""
        h = self.trunk(phi)
        length_logits = self.length_head(h)
        digit_logits = torch.stack([head(h) for head in self.digit_heads], dim=1)
        aux: dict[str, torch.Tensor] = {}
        if self.use_wheel_exceptions:
            aux["wheel_slot"] = self.wheel_slot_head(h)
            aux["exc_jump"] = self.exception_jump_head(h)
            aux["exc_drift"] = self.exception_drift_head(h).squeeze(-1)
        return length_logits, digit_logits, aux

    def get_head_weight_matrices(self) -> dict[str, torch.Tensor]:
        """Return detached weight matrix W_k for length head, digit heads, and aux wheel heads."""
        weights: dict[str, torch.Tensor] = {
            "length": self.length_head.proj.weight.detach().clone()
        }
        for k, head in enumerate(self.digit_heads):
            weights[f"d_{k}"] = head.proj.weight.detach().clone()
        if self.use_wheel_exceptions:
            weights["wheel_slot"] = self.wheel_slot_head.proj.weight.detach().clone()
            weights["exc_jump"] = self.exception_jump_head.proj.weight.detach().clone()
            weights["exc_drift"] = self.exception_drift_head.proj.weight.detach().clone()
        return weights

    def is_direct_linear_probe(self) -> bool:
        return self.mode == "spectral_probe" and self.probe_hidden_dim <= 0
