"""Standalone inference & verification script for trained BlindPrimeEigenNet checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from config import ExperimentConfig
from dataset import BlindIndexEncoder, encode_base_digits
from model import BlindPrimeEigenNet


def is_prime_deterministic(n: int) -> bool:
    """Fast deterministic primality test for integers < 2^64."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def decode_digits(digits_lsb: np.ndarray, length: int, base: int) -> int:
    val = 0
    power = 1
    for k in range(length):
        val += int(digits_lsb[k]) * power
        power *= base
    return val


def format_digits_msb(digits_lsb: np.ndarray, length: int, base: int) -> str:
    active = digits_lsb[:length][::-1]
    if base <= 10:
        return "".join(str(int(d)) for d in active)
    return "[" + ",".join(str(int(d)) for d in active) + "]"


def find_matching_primes_memmap(config: ExperimentConfig) -> Optional[np.memmap]:
    """Locate cached primes.bin if available for ground-truth lookup."""
    cache_root = Path(config.cache_dir)
    if not cache_root.exists():
        return None
    suffix = f"_b{config.base}_n{config.n_primes}"
    for sub in cache_root.iterdir():
        if sub.is_dir() and sub.name.endswith(suffix):
            primes_bin = sub / "primes.bin"
            if primes_bin.exists():
                n_items = primes_bin.stat().st_size // 8
                return np.memmap(primes_bin, dtype=np.int64, mode="r", shape=(n_items,))
    return None


@torch.no_grad()
def run_inference(args: argparse.Namespace) -> None:
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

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

    primes_mm = find_matching_primes_memmap(cfg)

    if args.n:
        indices = np.array([int(x) for x in args.n], dtype=np.int64)
    elif args.n_start is not None:
        indices = np.arange(args.n_start, args.n_start + args.count, dtype=np.int64)
    else:
        n_total = len(primes_mm) if primes_mm is not None else cfg.n_primes
        ood_lo = 4 + int(0.90 * n_total)
        ood_hi = 4 + n_total
        rng = np.random.default_rng(args.seed)
        indices = np.sort(rng.integers(ood_lo, ood_hi, size=args.count, dtype=np.int64))

    if np.any(indices < 4):
        raise ValueError("Prime index n must be >= 4 (since n=4 corresponds to prime 7).")

    idx_t = torch.from_numpy(indices).to(device)
    phi = encoder.encode_torch(idx_t, standardize_pnt=cfg.standardize_pnt_features)
    len_logits, dig_logits = model(phi)

    pred_lens = (len_logits.argmax(dim=-1).cpu().numpy() + 1)
    pred_digits = dig_logits.argmax(dim=-1).cpu().numpy()
    dig_probs = torch.softmax(dig_logits, dim=-1).max(dim=-1).values.cpu().numpy()

    print(
        f"Loaded {ckpt_path.name} (epoch={ckpt['epoch']}, val_mean_digit_acc={ckpt['val_mean_digit_acc']:.4f}, "
        f"mode={cfg.mode}, base={cfg.base}, device={device})"
    )
    print("-" * 105)

    exact_matches = 0
    digit_hits = 0
    digit_total = 0
    pred_prime_count = 0

    for i, n_val in enumerate(indices):
        n_int = int(n_val)
        p_len = int(pred_lens[i])
        p_dig = pred_digits[i]
        pred_val = decode_digits(p_dig, p_len, cfg.base)
        pred_is_prime = is_prime_deterministic(pred_val)
        pred_prime_count += int(pred_is_prime)
        mean_conf = float(np.mean(dig_probs[i, :p_len]))

        true_str = "N/A (no cache)"
        match_str = ""
        if primes_mm is not None and (n_int - 4) < len(primes_mm):
            true_p = int(primes_mm[n_int - 4])
            true_dig, true_len_arr = encode_base_digits(
                np.array([true_p], dtype=np.int64), cfg.base, d_max
            )
            t_len = int(true_len_arr[0])
            t_dig = true_dig[0]
            col_matches = (p_dig == t_dig)
            hits = int(np.sum(col_matches))
            digit_hits += hits
            digit_total += d_max
            is_exact = (pred_val == true_p)
            exact_matches += int(is_exact)
            true_str = f"{true_p:,} (len={t_len})"
            lsb_mask = "".join("+" if col_matches[k] else "." for k in range(d_max))
            match_str = f" | hits={hits}/{d_max} lsb=[{lsb_mask}]"

        pred_repr = format_digits_msb(p_dig, p_len, cfg.base)
        print(
            f"n={n_int:>10,} | pred={pred_val:>13,} ({pred_repr}, len={p_len}, conf={mean_conf:.2f}, "
            f"prime={str(pred_is_prime):<5}, mod30={pred_val % 30:>2}) | true={true_str}{match_str}"
        )

    print("-" * 105)
    summary = f"Tested {len(indices)} indices | Predicted-value is prime: {pred_prime_count}/{len(indices)}"
    if digit_total > 0:
        summary += f" | Digit acc: {digit_hits}/{digit_total} ({digit_hits/digit_total:.4f}) | Exact prime matches: {exact_matches}/{len(indices)}"
    print(summary)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a trained BlindPrimeEigenNet checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt or last_model.pt")
    parser.add_argument("--n", type=int, nargs="+", default=None, help="Explicit prime indices n >= 4 to predict")
    parser.add_argument("--n_start", type=int, default=None, help="Start index for contiguous slice prediction")
    parser.add_argument("--count", type=int, default=12, help="Number of samples for --n_start or random OOD")
    parser.add_argument("--seed", type=int, default=123, help="Random seed for OOD sampling")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda'")
    return parser.parse_args()


if __name__ == "__main__":
    run_inference(parse_args())
