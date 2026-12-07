"""Configuration dataclasses and CLI argument parser for BlindPrimeEigenNet."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional


@dataclass
class ExperimentConfig:
    """Hyperparameters and experiment settings for blind prime digit prediction."""

    # Number base and dataset scale
    base: int = 10
    n_primes: int = 500_000
    d_max: Optional[int] = None  # Auto-inferred from max prime in base B if None
    primes_path: Optional[str] = None  # Optional path to CSV/TXT file or dir (e.g. 50-Million-Primes)
    cache_dir: str = "data_cache"
    streaming: Optional[bool] = None  # Auto-enabled for n_primes >= 1_000_000 or primes_path
    preload_ram: bool = False  # Load compact arrays (~750 MB at 50M) into RAM to avoid disk seeks
    preload_gpu: bool = False  # Load compact arrays (~750 MB at 50M) directly into GPU VRAM

    # Model architecture
    mode: str = "spectral_probe"  # "spectral_probe" or "deep_blind"
    probe_hidden_dim: int = 0  # 0 => pure linear eigenstate probe; >0 => 1 hidden layer
    hidden_dim: int = 512  # Hidden width for deep_blind
    num_res_blocks: int = 4  # Residual blocks for deep_blind
    head_hidden_dim: int = 128  # Isolated per-head MLP width in deep_blind (0 => linear head)
    dropout: float = 0.1

    # Feature encoding Phi(n)
    num_log_periods: int = 32
    max_log_period: float = 1_000_000.0
    standardize_pnt_features: bool = True

    # Loss & training dynamics
    batch_size: int = 2048
    lr: float = 2e-3
    weight_decay: float = 1e-4
    epochs: int = 30
    boundary_boost: float = 2.5
    position_balance_alpha: float = 0.5  # 0.0 = uniform, 0.5 = sqrt inv change-rate
    use_recon_loss: bool = False
    recon_loss_weight: float = 0.05
    use_wheel_exceptions: bool = False  # Supervise Base-30 wheel spoke + 49/77/91 exception jumps
    wheel_loss_weight: float = 0.25
    split_mode: str = "sequential"  # "sequential" (OOD higher n) or "interleaved"
    amp: bool = False  # Enable FP16 autocast on CUDA GPUs

    # Diagnostics & IO
    diag_every: int = 5
    eval_batch_size: int = 8192
    max_eval_samples: int = 100_000  # Cap per-split eval rows when streaming huge datasets (0 = full)
    output_dir: str = "outputs"
    run_name: Optional[str] = None
    resume: Optional[str] = None  # Path to last_model.pt / best_model.pt to resume training
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"

    def is_streaming(self) -> bool:
        if self.streaming is not None:
            return self.streaming
        return self.n_primes >= 1_000_000 or self.primes_path is not None

    def resolve_device(self) -> str:
        import torch

        if self.device != "auto":
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def resolve_run_dir(self) -> Path:
        if self.run_name:
            base_path = Path(self.output_dir) / self.run_name
        else:
            tags = [f"base{self.base}", self.mode, f"n{self.n_primes}"]
            if self.split_mode != "sequential":
                tags.append(self.split_mode)
            if self.use_wheel_exceptions:
                tags.append("wheel")
            if self.use_recon_loss:
                tags.append("recon")
            base_path = Path(self.output_dir) / "_".join(tags)

        # Preserve prior trained models instead of overwriting existing checkpoints
        candidate = base_path
        version = 2
        while (candidate / "best_model.pt").exists():
            candidate = Path(self.output_dir) / f"{base_path.name}_v{version}"
            version += 1
        return candidate

    def to_dict(self) -> dict:
        return asdict(self)


def parse_args() -> ExperimentConfig:
    """Parse CLI arguments into an ExperimentConfig."""
    parser = argparse.ArgumentParser(
        description="Blind Index-to-Digit Prime Generator & Spectral Weight Probing"
    )
    parser.add_argument("--base", type=int, default=10, help="Number base (e.g., 6, 10, 12, 30)")
    parser.add_argument(
        "--n_primes",
        type=int,
        default=500_000,
        help="Number of training/eval primes after skipping {2, 3, 5} (supports up to 50_000_000+)",
    )
    parser.add_argument(
        "--d_max",
        type=int,
        default=None,
        help="Fixed digit count D_max (auto-computed from max prime if omitted)",
    )
    parser.add_argument(
        "--primes_path",
        type=str,
        default=None,
        help="Optional CSV/TXT file or folder of prime lists (e.g. CellEight/50-Million-Primes)",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="data_cache",
        help="Directory for compact memory-mapped arrays in streaming mode",
    )
    parser.add_argument(
        "--streaming",
        dest="streaming",
        action="store_true",
        default=None,
        help="Force disk-backed memmap + on-the-fly Phi(n) mode (auto-enabled for >=1M primes)",
    )
    parser.add_argument(
        "--no_streaming",
        dest="streaming",
        action="store_false",
        help="Force precomputed in-RAM Phi(n) mode",
    )
    parser.add_argument(
        "--preload_ram",
        action="store_true",
        help="Preload compact arrays (~750 MB at 50M) into RAM to avoid disk reads",
    )
    parser.add_argument(
        "--preload_gpu",
        action="store_true",
        help="Preload compact arrays (~750 MB at 50M) directly into GPU VRAM for max utilization",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="spectral_probe",
        choices=["spectral_probe", "deep_blind"],
        help="Model architecture mode",
    )
    parser.add_argument(
        "--probe_hidden_dim",
        type=int,
        default=0,
        help="Hidden dimension for spectral_probe (0 = pure linear eigenstate probe)",
    )
    parser.add_argument("--hidden_dim", type=int, default=512, help="Trunk width for deep_blind")
    parser.add_argument("--num_res_blocks", type=int, default=4, help="Residual blocks for deep_blind")
    parser.add_argument(
        "--head_hidden_dim",
        type=int,
        default=128,
        help="Per-head isolated MLP width in deep_blind (0 = linear heads)",
    )
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate in deep_blind")
    parser.add_argument("--num_log_periods", type=int, default=32, help="Log-spaced harmonic periods")
    parser.add_argument(
        "--max_log_period", type=float, default=1_000_000.0, help="Max period in log harmonic bank"
    )
    parser.add_argument("--batch_size", type=int, default=2048, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=2e-3, help="Peak learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument(
        "--boundary_boost",
        type=float,
        default=2.5,
        help="Sample weight multiplier on length-change / multi-column carry primes",
    )
    parser.add_argument(
        "--position_balance_alpha",
        type=float,
        default=0.5,
        help="Exponent for inverse transition-rate column balancing (0 = uniform)",
    )
    parser.add_argument(
        "--use_recon_loss",
        action="store_true",
        help="Enable training-only soft reconstruction SmoothL1 loss against ln(p_n)",
    )
    parser.add_argument(
        "--recon_loss_weight",
        type=float,
        default=0.05,
        help="Weight on soft reconstruction SmoothL1 regularizer",
    )
    parser.add_argument(
        "--use_wheel_exceptions",
        action="store_true",
        help="Enable auxiliary Base-30 wheel spoke & composite exception (49,77,91...) heads",
    )
    parser.add_argument(
        "--wheel_loss_weight",
        type=float,
        default=0.25,
        help="Weight on auxiliary wheel-exception heads",
    )
    parser.add_argument(
        "--split_mode",
        type=str,
        default="sequential",
        choices=["sequential", "interleaved"],
        help="'sequential' = strict OOD higher n (80/10/10); 'interleaved' = blocked 8/1/1 across full range",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use FP16 automatic mixed precision on CUDA GPUs",
    )
    parser.add_argument(
        "--diag_every",
        type=int,
        default=5,
        help="Run spectral weight & eigenstate diagnostics every N epochs",
    )
    parser.add_argument("--eval_batch_size", type=int, default=8192, help="Evaluation batch size")
    parser.add_argument(
        "--max_eval_samples",
        type=int,
        default=100_000,
        help="Max contiguous samples evaluated per split during diagnostics (0 = full split)",
    )
    parser.add_argument("--output_dir", type=str, default="outputs", help="Root output directory")
    parser.add_argument("--run_name", type=str, default=None, help="Optional run subdirectory name")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume training from")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda'")

    args = parser.parse_args()
    return ExperimentConfig(**vars(args))
