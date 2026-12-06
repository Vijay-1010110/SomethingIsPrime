"""Predict consecutive primes in a row, measure signed/relative error, and plot convergence/divergence."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import ExperimentConfig
from dataset import BlindIndexEncoder, generate_primes_after_5
from infer import decode_digits, find_matching_primes_memmap
from model import BlindPrimeEigenNet


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Consecutive prime prediction error & trajectory plotter")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--n_start", type=int, default=4, help="Starting prime index n >= 4")
    parser.add_argument("--count", type=int, default=500, help="Number of consecutive primes to predict")
    parser.add_argument("--step", type=int, default=1, help="Stride between indices (1 = every prime in a row)")
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--out_plot", type=str, default="trajectory_error.png")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ExperimentConfig(**ckpt["config"])
    d_max = int(ckpt["d_max"])

    encoder = BlindIndexEncoder(
        base=cfg.base,
        d_max=d_max,
        num_log_periods=cfg.num_log_periods,
        max_log_period=cfg.max_log_period,
    )
    encoder.pnt_mean = np.array(ckpt["pnt_mean"], dtype=np.float64)
    encoder.pnt_std = np.array(ckpt["pnt_std"], dtype=np.float64)

    model = BlindPrimeEigenNet(
        in_features=encoder.num_features,
        base=cfg.base,
        d_max=d_max,
        mode=cfg.mode,
        probe_hidden_dim=cfg.probe_hidden_dim,
        hidden_dim=cfg.hidden_dim,
        num_res_blocks=cfg.num_res_blocks,
        head_hidden_dim=cfg.head_hidden_dim,
        dropout=cfg.dropout,
        use_wheel_exceptions=cfg.use_wheel_exceptions,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    indices = np.arange(args.n_start, args.n_start + args.count * args.step, args.step, dtype=np.int64)
    max_n_needed = int(indices[-1]) - 3

    primes_mm = find_matching_primes_memmap(cfg)
    if primes_mm is not None and max_n_needed <= len(primes_mm):
        true_primes = np.asarray(primes_mm[indices - 4], dtype=np.int64)
    else:
        _, all_p = generate_primes_after_5(max_n_needed)
        true_primes = all_p[indices - 4]

    pred_primes = np.empty(len(indices), dtype=np.int64)
    for start in range(0, len(indices), args.batch_size):
        end = min(start + args.batch_size, len(indices))
        idx_t = torch.from_numpy(indices[start:end]).to(device)
        phi = encoder.encode_torch(idx_t, standardize_pnt=cfg.standardize_pnt_features)
        len_logits, dig_logits = model(phi)
        p_lens = len_logits.argmax(dim=-1).cpu().numpy() + 1
        p_digs = dig_logits.argmax(dim=-1).cpu().numpy()
        for j in range(end - start):
            pred_primes[start + j] = decode_digits(p_digs[j], int(p_lens[j]), cfg.base)

    signed_err = pred_primes.astype(np.float64) - true_primes.astype(np.float64)
    abs_err = np.abs(signed_err)
    rel_err_pct = (abs_err / np.maximum(true_primes.astype(np.float64), 1.0)) * 100.0

    print(f"Trajectory Test: n=[{indices[0]:,} .. {indices[-1]:,}] ({len(indices)} primes, step={args.step})")
    print(f"  Mean Signed Error : {np.mean(signed_err):+,.1f}")
    print(f"  Mean Abs Error    : {np.mean(abs_err):,.1f}")
    print(f"  Median Abs Error  : {np.median(abs_err):,.1f}")
    print(f"  Max Abs Error     : {np.max(abs_err):,.1f}")
    print(f"  Mean Rel Error (%) : {np.mean(rel_err_pct):.4f}%")
    print(f"  Exact Matches     : {int(np.sum(abs_err == 0))}/{len(indices)}")

    # 3-panel plot
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    ax1.plot(indices, true_primes, label="True Prime p_n", linewidth=1.8)
    ax1.plot(indices, pred_primes, label="Predicted p_n", linewidth=1.2, alpha=0.85)
    ax1.set_ylabel("Prime Value")
    ax1.set_title(f"Consecutive Prediction Trajectory ({ckpt_path.parent.name})")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax2.plot(indices, signed_err, alpha=0.55, linewidth=1.0, label="Signed Error (pred - true)")
    win = max(5, min(50, len(indices) // 10))
    if len(indices) >= win:
        rolling = np.convolve(signed_err, np.ones(win) / win, mode="valid")
        ax2.plot(indices[win - 1 :], rolling, linewidth=2.0, label=f"Rolling Mean (w={win})")
    ax2.set_ylabel("Signed Error")
    ax2.grid(alpha=0.3)
    ax2.legend()

    ax3.plot(indices, rel_err_pct, linewidth=1.2, color="tab:orange", label="Relative Error (%)")
    ax3.set_xlabel("Prime Index n")
    ax3.set_ylabel("Rel Error (%)")
    ax3.grid(alpha=0.3)
    ax3.legend()

    fig.tight_layout()
    fig.savefig(args.out_plot, dpi=150)
    plt.close(fig)
    print(f"Saved trajectory plot to: {args.out_plot}")


if __name__ == "__main__":
    main()
