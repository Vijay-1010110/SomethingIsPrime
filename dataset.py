"""Prime generation, GitHub CSV loading, base-B decomposition, and Phi(n) encoding."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import torch

from config import ExperimentConfig


WHEEL_PERIODS: tuple[int, ...] = (2, 4, 8, 12, 24, 30, 60, 210, 2310)
COPRIME_PRIME_PERIODS: tuple[int, ...] = (7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
WHEEL_30_RESIDUES: tuple[int, ...] = (1, 7, 11, 13, 17, 19, 23, 29)
WHEEL_30_SLOT_LUT_NP: np.ndarray = np.full(30, -1, dtype=np.int64)
for _slot_idx, _res in enumerate(WHEEL_30_RESIDUES):
    WHEEL_30_SLOT_LUT_NP[_res] = _slot_idx


def compute_wheel_targets_np(
    primes: np.ndarray,
    prev_primes: np.ndarray,
    g_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Base-30 wheel spoke (0..7), skipped composite exceptions (0..4), and log1p cumulative exceptions."""
    p = primes.astype(np.int64, copy=False)
    pp = prev_primes.astype(np.int64, copy=False)
    slot = WHEEL_30_SLOT_LUT_NP[p % 30]
    prev_slot = WHEEL_30_SLOT_LUT_NP[pp % 30]
    wheel_m = 8 * (p // 30) + slot
    prev_wheel_m = 8 * (pp // 30) + prev_slot
    n_ge7 = g_idx.astype(np.int64) + 1  # p=7 at g_idx=0 has wheel_m=1, n_ge7=1 => 0 exceptions
    cum_exc = np.maximum(wheel_m - n_ge7, 0)
    log_cum_exc = np.log1p(cum_exc.astype(np.float64)).astype(np.float32)
    exc_jump = np.clip(wheel_m - prev_wheel_m - 1, 0, 4)
    exc_jump[g_idx == 0] = 0
    return slot, exc_jump, log_cum_exc


def compute_wheel_targets_torch(
    primes: torch.Tensor,
    prev_primes: torch.Tensor,
    g_idx: torch.Tensor,
    slot_lut: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-native Base-30 wheel spoke, exception jump (49,77,91...), and log1p cumulative exceptions."""
    p = primes.to(torch.int64)
    pp = prev_primes.to(torch.int64)
    slot = slot_lut[p % 30]
    prev_slot = slot_lut[pp % 30]
    wheel_m = 8 * torch.div(p, 30, rounding_mode="floor") + slot
    prev_wheel_m = 8 * torch.div(pp, 30, rounding_mode="floor") + prev_slot
    n_ge7 = g_idx.to(torch.int64) + 1
    cum_exc = torch.clamp(wheel_m - n_ge7, min=0)
    log_cum_exc = torch.log1p(cum_exc.to(torch.float32))
    exc_jump = torch.clamp(wheel_m - prev_wheel_m - 1, min=0, max=4)
    exc_jump = torch.where(g_idx == 0, torch.zeros_like(exc_jump), exc_jump)
    return slot, exc_jump, log_cum_exc


def _sieve_upper_bound(total_primes: int) -> int:
    """Rosser-Schoenfeld upper bound for the n-th prime."""
    if total_primes < 6:
        return 20
    n = float(total_primes)
    bound = n * (math.log(n) + math.log(math.log(n)) + 2.0)
    return int(math.ceil(bound)) + 32


def _odd_primes_up_to(limit: int) -> np.ndarray:
    """Return odd primes <= limit as int64."""
    if limit < 3:
        return np.empty(0, dtype=np.int64)
    half = (limit - 1) // 2
    is_prime = np.ones(half, dtype=bool)
    max_i = (int(math.isqrt(limit)) - 1) // 2
    for i in range(max_i):
        if is_prime[i]:
            p = 2 * i + 3
            start = (p * p - 3) // 2
            is_prime[start::p] = False
    return (2 * np.flatnonzero(is_prime) + 3).astype(np.int64)


def generate_primes_after_5(n_primes: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate `n_primes` primes strictly >= 7 in memory using a vectorized odd sieve."""
    if n_primes < 10:
        raise ValueError("n_primes must be at least 10 for meaningful Train/Val/OOD splits.")

    total_needed = n_primes + 3
    limit = _sieve_upper_bound(total_needed)

    while True:
        odd_primes = _odd_primes_up_to(limit)
        primes_ge_7 = odd_primes[2:]
        if len(primes_ge_7) >= n_primes:
            primes = primes_ge_7[:n_primes].copy()
            indices = np.arange(4, 4 + n_primes, dtype=np.int64)
            return indices, primes
        limit = int(limit * 1.25) + 64


def generate_primes_segmented_to_bin(n_primes: int, out_bin_path: Path) -> int:
    """Generate `n_primes` primes >= 7 using a low-RAM segmented sieve (<30 MB RAM)."""
    if n_primes < 10:
        raise ValueError("n_primes must be at least 10.")

    limit = _sieve_upper_bound(n_primes + 3)
    base_limit = int(math.isqrt(limit)) + 1
    base_primes = _odd_primes_up_to(base_limit)

    segment_odds = 1_000_000  # 1 MB bool buffer covering a span of 2,000,000 integers
    written = 0
    low_odd = 7  # start strictly after {2, 3, 5}

    with out_bin_path.open("wb") as f:
        while written < n_primes:
            seg_len = segment_odds
            high_odd = low_odd + 2 * seg_len
            is_prime = np.ones(seg_len, dtype=bool)

            seg_max_val = high_odd - 2
            for p in base_primes:
                p_int = int(p)
                if p_int * p_int > seg_max_val:
                    break
                start_val = p_int * p_int
                if start_val < low_odd:
                    rem = low_odd % p_int
                    start_val = low_odd if rem == 0 else low_odd + (p_int - rem)
                if start_val % 2 == 0:
                    start_val += p_int
                start_idx = (start_val - low_odd) // 2
                if start_idx < seg_len:
                    is_prime[start_idx::p_int] = False

            chunk = (low_odd + 2 * np.flatnonzero(is_prime)).astype(np.int64)
            need = n_primes - written
            if len(chunk) > need:
                chunk = chunk[:need]
            chunk.tofile(f)
            written += len(chunk)
            low_odd = high_odd

    return written


def _natural_sort_key(path: Path) -> list:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def load_primes_from_path_to_bin(
    primes_path: Path,
    out_bin_path: Path,
    max_primes: Optional[int] = None,
) -> int:
    """Stream primes from a CSV/TXT file or directory (e.g. CellEight/50-Million-Primes)."""
    if not primes_path.exists():
        raise FileNotFoundError(f"primes_path not found: {primes_path}")

    if primes_path.is_dir():
        files = sorted(
            [p for p in primes_path.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".txt"}],
            key=_natural_sort_key,
        )
        if not files:
            raise ValueError(f"No .csv or .txt files found in {primes_path}")
    else:
        files = [primes_path]

    written = 0
    buf: list[int] = []
    flush_size = 250_000
    token_re = re.compile(r"\d+")

    with out_bin_path.open("wb") as out_f:
        for file_path in files:
            with file_path.open("r", encoding="utf-8", errors="ignore") as in_f:
                for line in in_f:
                    for match in token_re.findall(line):
                        val = int(match)
                        if val <= 5:
                            continue
                        buf.append(val)
                        if len(buf) >= flush_size:
                            arr = np.asarray(buf, dtype=np.int64)
                            if max_primes is not None and written + len(arr) > max_primes:
                                arr = arr[: max_primes - written]
                            arr.tofile(out_f)
                            written += len(arr)
                            buf.clear()
                            if max_primes is not None and written >= max_primes:
                                return written
        if buf and (max_primes is None or written < max_primes):
            arr = np.asarray(buf, dtype=np.int64)
            if max_primes is not None and written + len(arr) > max_primes:
                arr = arr[: max_primes - written]
            arr.tofile(out_f)
            written += len(arr)

    if written < 10:
        raise ValueError(f"Parsed fewer than 10 primes >= 7 from {primes_path}")
    return written


def infer_required_d_max(max_val: int, base: int) -> int:
    """Return minimum digit count needed to represent `max_val` in `base`."""
    d = 1
    cur = base
    while cur <= max_val:
        d += 1
        cur *= base
    return d


def encode_base_digits(
    values: np.ndarray,
    base: int,
    d_max: int,
    dtype: np.dtype | type = np.int64,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert integers to LSB-first fixed-length base-B digits and active digit lengths."""
    n = len(values)
    digits = np.zeros((n, d_max), dtype=dtype)
    lengths = np.ones(n, dtype=dtype)
    rem = values.copy()
    for k in range(d_max):
        col = rem % base
        digits[:, k] = col
        if k > 0:
            lengths[rem > 0] = k + 1
        rem //= base
    if np.any(rem > 0):
        raise ValueError(f"d_max={d_max} is too small for max value {values.max()} in base {base}.")
    return digits, lengths


def compute_boundary_mask(primes: np.ndarray, lengths: np.ndarray, base: int) -> np.ndarray:
    """Return boolean mask of length-jump or multi-column carry rollover transitions."""
    is_boundary = np.zeros(len(primes), dtype=bool)
    if len(primes) > 1:
        len_jump = lengths[1:] > lengths[:-1]
        multi_col_carry = (primes[1:] // (base * base)) != (primes[:-1] // (base * base))
        is_boundary[1:] = len_jump | multi_col_carry
    return is_boundary


def compute_position_weights_from_rates(
    change_rates: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Compute column-balanced loss weights from empirical digit change rates."""
    d_max = len(change_rates)
    if alpha <= 0.0:
        return np.ones(d_max, dtype=np.float32)
    raw = 1.0 / np.power(np.maximum(change_rates, 1e-4), alpha)
    raw = np.clip(raw, 0.25, 6.0)
    raw = raw / np.mean(raw)
    return raw.astype(np.float32)


class BlindIndexEncoder:
    """Deterministic injective multi-scale encoder Phi(n) using index n alone."""

    def __init__(self, base: int, d_max: int, num_log_periods: int, max_log_period: float):
        self.base = base
        self.d_max = d_max
        self.num_log_periods = num_log_periods
        self.max_log_period = max_log_period

        existing = set(float(p) for p in WHEEL_PERIODS + COPRIME_PRIME_PERIODS)
        raw_log = np.geomspace(2.5, max_log_period, num=num_log_periods)
        self.log_periods = np.array(
            [p for p in raw_log if all(abs(p - e) > 1e-3 for e in existing)],
            dtype=np.float64,
        )

        self.names: list[str] = []
        self.groups: list[str] = []
        self.periods: list[Optional[float]] = []
        self._build_metadata()

        self.pnt_mean = np.zeros(3, dtype=np.float64)
        self.pnt_std = np.ones(3, dtype=np.float64)
        self._torch_cache: dict[torch.device, dict[str, torch.Tensor]] = {}

    def _build_metadata(self) -> None:
        for name in ("pnt_ln_n", "pnt_ln_ln_n", f"pnt_log{self.base}_n_ln_n"):
            self.names.append(name)
            self.groups.append("pnt_scale")
            self.periods.append(None)

        for k in range(self.d_max):
            for suffix in ("raw", "sin", "cos"):
                self.names.append(f"phase_col{k}_{suffix}")
                self.groups.append("phase_clock")
                self.periods.append(float(self.base**k))

        for p in WHEEL_PERIODS:
            for fn in ("sin", "cos"):
                self.names.append(f"wheel_{fn}_P={p}")
                self.groups.append("wheel_harmonic")
                self.periods.append(float(p))

        for p in COPRIME_PRIME_PERIODS:
            for fn in ("sin", "cos"):
                self.names.append(f"prime_{fn}_P={p}")
                self.groups.append("prime_harmonic")
                self.periods.append(float(p))

        for p in self.log_periods:
            for fn in ("sin", "cos"):
                self.names.append(f"logfreq_{fn}_P={p:.2f}")
                self.groups.append("log_harmonic")
                self.periods.append(float(p))

        for k in range(self.d_max):
            self.names.append(f"index_digit_col{k}")
            self.groups.append("index_digits")
            self.periods.append(None)

    @property
    def num_features(self) -> int:
        return len(self.names)

    def _compute_pnt_raw(self, n_arr: np.ndarray) -> np.ndarray:
        nf = n_arr.astype(np.float64)
        ln_n = np.log(nf)
        ln_ln_n = np.log(ln_n)
        log_b_est = np.log(nf * ln_n) / math.log(self.base)
        return np.stack([ln_n, ln_ln_n, log_b_est], axis=1)

    def fit_pnt_stats(self, train_indices: np.ndarray) -> None:
        pnt = self._compute_pnt_raw(train_indices)
        self.pnt_mean = np.mean(pnt, axis=0)
        self.pnt_std = np.maximum(np.std(pnt, axis=0), 1e-6)
        self._torch_cache.clear()

    def fit_pnt_stats_from_range(self, start_n: int, count: int, chunk_size: int = 1_000_000) -> None:
        """Compute exact train PNT mean/std over contiguous integer range [start_n, start_n+count) in O(1) RAM."""
        total_sum = np.zeros(3, dtype=np.float64)
        total_sq = np.zeros(3, dtype=np.float64)
        for offset in range(0, count, chunk_size):
            end = min(offset + chunk_size, count)
            idx_chunk = np.arange(start_n + offset, start_n + end, dtype=np.int64)
            pnt = self._compute_pnt_raw(idx_chunk)
            total_sum += np.sum(pnt, axis=0)
            total_sq += np.sum(pnt * pnt, axis=0)
        mean = total_sum / float(count)
        var = np.maximum((total_sq / float(count)) - (mean * mean), 1e-12)
        self.pnt_mean = mean
        self.pnt_std = np.sqrt(var)
        self._torch_cache.clear()

    def transform(self, indices: np.ndarray, standardize_pnt: bool = True, chunk_size: int = 250_000) -> np.ndarray:
        """Encode integer indices `n` into float32 matrix of shape (len(indices), num_features)."""
        n_total = len(indices)
        out = np.empty((n_total, self.num_features), dtype=np.float32)
        two_pi = 2.0 * math.pi
        denom_digit = float(max(self.base - 1, 1))

        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            n_chunk = indices[start:end]
            nf = n_chunk.astype(np.float64)
            ln_n = np.log(nf)
            n_ln_n = nf * ln_n

            col = 0
            pnt = self._compute_pnt_raw(n_chunk)
            if standardize_pnt:
                pnt = (pnt - self.pnt_mean) / self.pnt_std
            out[start:end, col : col + 3] = pnt.astype(np.float32)
            col += 3

            for k in range(self.d_max):
                scale = float(self.base**k)
                phase = np.mod(n_ln_n / scale, 1.0)
                angle = two_pi * phase
                out[start:end, col] = phase.astype(np.float32)
                out[start:end, col + 1] = np.sin(angle).astype(np.float32)
                out[start:end, col + 2] = np.cos(angle).astype(np.float32)
                col += 3

            for p in WHEEL_PERIODS:
                angle = two_pi * (np.mod(nf, float(p)) / float(p))
                out[start:end, col] = np.sin(angle).astype(np.float32)
                out[start:end, col + 1] = np.cos(angle).astype(np.float32)
                col += 2

            for p in COPRIME_PRIME_PERIODS:
                angle = two_pi * (np.mod(nf, float(p)) / float(p))
                out[start:end, col] = np.sin(angle).astype(np.float32)
                out[start:end, col + 1] = np.cos(angle).astype(np.float32)
                col += 2

            for p in self.log_periods:
                angle = two_pi * (np.mod(nf, float(p)) / float(p))
                out[start:end, col] = np.sin(angle).astype(np.float32)
                out[start:end, col + 1] = np.cos(angle).astype(np.float32)
                col += 2

            rem = n_chunk.copy()
            for k in range(self.d_max):
                out[start:end, col + k] = ((rem % self.base) / denom_digit).astype(np.float32)
                rem //= self.base
            col += self.d_max

            assert col == self.num_features

        return out

    def _get_torch_constants(self, device: torch.device) -> dict[str, torch.Tensor]:
        if device not in self._torch_cache:
            all_periods = np.concatenate(
                [
                    np.array(WHEEL_PERIODS, dtype=np.float64),
                    np.array(COPRIME_PRIME_PERIODS, dtype=np.float64),
                    self.log_periods,
                ]
            )
            base_scales = np.array([float(self.base**k) for k in range(self.d_max)], dtype=np.float64)
            base_powers_i64 = np.array([self.base**k for k in range(self.d_max)], dtype=np.int64)
            self._torch_cache[device] = {
                "pnt_mean": torch.tensor(self.pnt_mean, dtype=torch.float64, device=device),
                "pnt_std": torch.tensor(self.pnt_std, dtype=torch.float64, device=device),
                "base_scales": torch.tensor(base_scales, dtype=torch.float64, device=device),
                "base_powers_i64": torch.tensor(base_powers_i64, dtype=torch.int64, device=device),
                "all_periods": torch.tensor(all_periods, dtype=torch.float64, device=device),
            }
        return self._torch_cache[device]

    def encode_torch(
        self,
        indices: torch.Tensor,
        standardize_pnt: bool = True,
    ) -> torch.Tensor:
        """Vectorized on-the-fly Phi(n) encoding in PyTorch (CPU or GPU)."""
        device = indices.device
        c = self._get_torch_constants(device)
        two_pi = 2.0 * math.pi
        denom_digit = float(max(self.base - 1, 1))

        nf = indices.to(torch.float64)
        ln_n = torch.log(nf)
        ln_ln_n = torch.log(ln_n)
        n_ln_n = nf * ln_n
        log_b_est = torch.log(n_ln_n) / math.log(self.base)

        # 1. PNT scale (B, 3)
        pnt = torch.stack([ln_n, ln_ln_n, log_b_est], dim=1)
        if standardize_pnt:
            pnt = (pnt - c["pnt_mean"]) / c["pnt_std"]

        # 2. Positional rollover phase clocks (B, 3 * d_max) — exact mod in f64, trig in f32
        two_pi_f32 = float(two_pi)
        phases = torch.remainder(
            n_ln_n.unsqueeze(1) / c["base_scales"].unsqueeze(0), 1.0
        ).to(torch.float32)
        phase_angles = two_pi_f32 * phases
        phase_feats = torch.stack(
            [phases, torch.sin(phase_angles), torch.cos(phase_angles)], dim=2
        ).reshape(indices.shape[0], 3 * self.d_max)

        # 3. Harmonic banks (B, 2 * P_total) — exact mod in f64, trig in f32
        periods = c["all_periods"].unsqueeze(0)
        harm_frac = (torch.remainder(nf.unsqueeze(1), periods) / periods).to(torch.float32)
        harm_angles = two_pi_f32 * harm_frac
        harm_feats = torch.stack(
            [torch.sin(harm_angles), torch.cos(harm_angles)], dim=2
        ).reshape(indices.shape[0], 2 * len(c["all_periods"]))

        # 4. Base-B digits of index n (B, d_max)
        n_i64 = indices.to(torch.int64).unsqueeze(1)
        idx_digits = (
            torch.div(n_i64, c["base_powers_i64"].unsqueeze(0), rounding_mode="floor") % self.base
        ).to(torch.float32) / denom_digit

        return torch.cat(
            [pnt.to(torch.float32), phase_feats, harm_feats, idx_digits],
            dim=1,
        )


class PrimeSplitView:
    """Unified split interface supporting in-RAM tensors, memmap streaming, and GPU VRAM preload."""

    def __init__(
        self,
        start: int,
        end: int,
        primes_arr: Optional[np.ndarray],
        digits_arr: Optional[np.ndarray],
        lengths_arr: Optional[np.ndarray],
        boundary_arr: Optional[np.ndarray],
        boundary_boost: float,
        encoder: BlindIndexEncoder,
        standardize_pnt: bool,
        precomputed_features: Optional[torch.Tensor] = None,
        gpu_tensors: Optional[dict[str, torch.Tensor]] = None,
        row_indices: Optional[np.ndarray] = None,
        include_wheel_targets: bool = False,
    ):
        self.start = start
        self.end = end
        self.row_indices = row_indices
        self.n_items = len(row_indices) if row_indices is not None else (end - start)
        self.primes_arr = primes_arr
        self.digits_arr = digits_arr
        self.lengths_arr = lengths_arr
        self.boundary_arr = boundary_arr
        self.boundary_boost = boundary_boost
        self.encoder = encoder
        self.standardize_pnt = standardize_pnt
        self.precomputed_features = precomputed_features
        self.gpu_tensors = gpu_tensors
        self.include_wheel_targets = include_wheel_targets
        self._gpu_row_indices: Optional[torch.Tensor] = None
        self._gpu_slot_lut: Optional[torch.Tensor] = None

        if gpu_tensors is not None:
            gpu_dev = gpu_tensors["digits"].device
            if row_indices is not None:
                self._gpu_row_indices = torch.from_numpy(row_indices.astype(np.int64)).to(gpu_dev)
            if include_wheel_targets:
                self._gpu_slot_lut = torch.from_numpy(WHEEL_30_SLOT_LUT_NP).to(gpu_dev)

    def __len__(self) -> int:
        return self.n_items

    def _resolve_g_idx_np(self, local_idx: np.ndarray) -> np.ndarray:
        if self.row_indices is not None:
            return self.row_indices[local_idx]
        return self.start + local_idx

    def _slice_gpu_tensors(
        self,
        g_idx: torch.Tensor,
    ) -> tuple:
        assert self.gpu_tensors is not None
        gpu = self.gpu_tensors
        digits_t = gpu["digits"][g_idx].to(torch.int64)
        len_t = gpu["lengths"][g_idx].to(torch.int64) - 1
        b_mask = gpu["boundary"][g_idx]
        sw_t = torch.where(b_mask != 0, self.boundary_boost, 1.0)
        primes_t = gpu["primes"][g_idx]
        ln_p_t = torch.log(primes_t.to(torch.float32))
        phi_t = self.encoder.encode_torch(g_idx + 4, standardize_pnt=self.standardize_pnt)

        wheel_targets = None
        if self.include_wheel_targets:
            assert self._gpu_slot_lut is not None
            prev_idx = torch.clamp(g_idx - 1, min=0)
            prev_primes_t = gpu["primes"][prev_idx]
            wheel_targets = compute_wheel_targets_torch(
                primes_t, prev_primes_t, g_idx, self._gpu_slot_lut
            )
        return phi_t, digits_t, len_t, sw_t, ln_p_t, wheel_targets

    def _slice_batch_tensors(
        self,
        local_idx: np.ndarray,
        device: torch.device,
    ) -> tuple:
        g_idx = self._resolve_g_idx_np(local_idx)
        if self.gpu_tensors is not None:
            g_t = torch.from_numpy(g_idx.astype(np.int64)).to(device)
            return self._slice_gpu_tensors(g_t)

        assert self.digits_arr is not None and self.lengths_arr is not None
        assert self.boundary_arr is not None and self.primes_arr is not None
        digits_t = torch.from_numpy(self.digits_arr[g_idx].astype(np.int64, copy=False)).to(
            device, non_blocking=True
        )
        len_t = (
            torch.from_numpy(self.lengths_arr[g_idx].astype(np.int64, copy=False)).to(
                device, non_blocking=True
            )
            - 1
        )
        b_mask = self.boundary_arr[g_idx]
        sw_np = np.where(b_mask, self.boundary_boost, 1.0).astype(np.float32)
        sw_t = torch.from_numpy(sw_np).to(device, non_blocking=True)
        primes_np = self.primes_arr[g_idx]
        ln_p_t = torch.from_numpy(np.log(primes_np.astype(np.float64)).astype(np.float32)).to(
            device, non_blocking=True
        )

        if self.precomputed_features is not None:
            phi_t = self.precomputed_features[local_idx].to(device, non_blocking=True)
        else:
            idx_t = torch.from_numpy((g_idx + 4).astype(np.int64)).to(device, non_blocking=True)
            phi_t = self.encoder.encode_torch(idx_t, standardize_pnt=self.standardize_pnt)

        wheel_targets = None
        if self.include_wheel_targets:
            prev_idx = np.maximum(g_idx - 1, 0)
            prev_primes_np = self.primes_arr[prev_idx]
            w_slot, exc_jump, log_cum = compute_wheel_targets_np(primes_np, prev_primes_np, g_idx)
            wheel_targets = (
                torch.from_numpy(w_slot).to(device, non_blocking=True),
                torch.from_numpy(exc_jump).to(device, non_blocking=True),
                torch.from_numpy(log_cum).to(device, non_blocking=True),
            )

        return phi_t, digits_t, len_t, sw_t, ln_p_t, wheel_targets

    def iter_batches(
        self,
        batch_size: int,
        shuffle: bool,
        device: torch.device,
        block_size: int = 65_536,
        super_blocks: int = 8,
        max_samples: Optional[int] = None,
    ) -> Iterator[tuple]:
        """Yield vectorized batches (100% on-GPU when preloaded, else block-shuffled)."""
        n_limit = self.n_items if max_samples is None else min(self.n_items, max_samples)

        if self.gpu_tensors is not None:
            gpu_dev = self.gpu_tensors["digits"].device
            if shuffle:
                perm = torch.randperm(n_limit, device=gpu_dev)
                for offset in range(0, n_limit, batch_size):
                    loc = perm[offset : min(offset + batch_size, n_limit)]
                    g_idx = self._gpu_row_indices[loc] if self._gpu_row_indices is not None else (self.start + loc)
                    yield self._slice_gpu_tensors(g_idx)
            else:
                for offset in range(0, n_limit, batch_size):
                    end = min(offset + batch_size, n_limit)
                    if self._gpu_row_indices is not None:
                        g_idx = self._gpu_row_indices[offset:end]
                    else:
                        g_idx = torch.arange(self.start + offset, self.start + end, dtype=torch.int64, device=gpu_dev)
                    yield self._slice_gpu_tensors(g_idx)
            return

        if not shuffle:
            for offset in range(0, n_limit, batch_size):
                end = min(offset + batch_size, n_limit)
                local_idx = np.arange(offset, end, dtype=np.int64)
                yield self._slice_batch_tensors(local_idx, device)
            return

        if self.precomputed_features is not None or n_limit <= block_size * super_blocks:
            perm = np.random.permutation(n_limit)
            for offset in range(0, n_limit, batch_size):
                local_idx = perm[offset : min(offset + batch_size, n_limit)]
                yield self._slice_batch_tensors(local_idx, device)
            return

        # Two-level buffered shuffle: sequential block reads + in-buffer permutation
        blocks = [
            (b_start, min(b_start + block_size, n_limit))
            for b_start in range(0, n_limit, block_size)
        ]
        block_order = np.random.permutation(len(blocks))
        for group_start in range(0, len(block_order), super_blocks):
            group_ids = block_order[group_start : group_start + super_blocks]
            idx_parts = [np.arange(blocks[b_id][0], blocks[b_id][1], dtype=np.int64) for b_id in group_ids]
            buf_idx = np.concatenate(idx_parts)
            np.random.shuffle(buf_idx)
            for offset in range(0, len(buf_idx), batch_size):
                local_idx = buf_idx[offset : min(offset + batch_size, len(buf_idx))]
                yield self._slice_batch_tensors(local_idx, device)

    def num_batches(self, batch_size: int, max_samples: Optional[int] = None) -> int:
        n_limit = self.n_items if max_samples is None else min(self.n_items, max_samples)
        return (n_limit + batch_size - 1) // batch_size

    def get_probe_features(self, n_samples: int, device: torch.device) -> torch.Tensor:
        count = min(n_samples, self.n_items)
        if self.precomputed_features is not None:
            return self.precomputed_features[:count].to(device)
        g_idx = self._resolve_g_idx_np(np.arange(count, dtype=np.int64))
        idx_t = torch.from_numpy((g_idx + 4).astype(np.int64)).to(device)
        return self.encoder.encode_torch(idx_t, standardize_pnt=self.standardize_pnt)

    def get_targets_slice(self, n_items: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (primes, digits, length_classes) as numpy arrays for evaluation."""
        if self.row_indices is not None:
            sel = self.row_indices[:n_items]
            if self.gpu_tensors is not None:
                gpu = self.gpu_tensors
                sel_t = self._gpu_row_indices[:n_items]  # type: ignore[index]
                return (
                    gpu["primes"][sel_t].cpu().numpy().astype(np.int64),
                    gpu["digits"][sel_t].cpu().numpy(),
                    gpu["lengths"][sel_t].cpu().numpy() - 1,
                )
            assert self.primes_arr is not None and self.digits_arr is not None and self.lengths_arr is not None
            return (
                np.asarray(self.primes_arr[sel], dtype=np.int64),
                np.asarray(self.digits_arr[sel], dtype=np.uint8),
                np.asarray(self.lengths_arr[sel], dtype=np.uint8) - 1,
            )

        lo, hi = self.start, self.start + n_items
        if self.gpu_tensors is not None:
            gpu = self.gpu_tensors
            primes_np = gpu["primes"][lo:hi].cpu().numpy().astype(np.int64)
            digits_np = gpu["digits"][lo:hi].cpu().numpy()
            len_cls_np = gpu["lengths"][lo:hi].cpu().numpy() - 1
            return primes_np, digits_np, len_cls_np
        assert self.primes_arr is not None and self.digits_arr is not None and self.lengths_arr is not None
        primes_np = np.asarray(self.primes_arr[lo:hi], dtype=np.int64)
        digits_np = np.asarray(self.digits_arr[lo:hi], dtype=np.uint8)
        len_cls_np = np.asarray(self.lengths_arr[lo:hi], dtype=np.uint8) - 1
        return primes_np, digits_np, len_cls_np

    def get_sample_row(self, local_idx: int) -> tuple[int, int, int, np.ndarray]:
        g = int(self.row_indices[local_idx]) if self.row_indices is not None else (self.start + local_idx)
        if self.gpu_tensors is not None:
            gpu = self.gpu_tensors
            return (
                int(g + 4),
                int(gpu["primes"][g].item()),
                int(gpu["lengths"][g].item()),
                gpu["digits"][g].cpu().numpy().astype(np.int64),
            )
        assert self.primes_arr is not None and self.digits_arr is not None and self.lengths_arr is not None
        return (
            int(g + 4),
            int(self.primes_arr[g]),
            int(self.lengths_arr[g]),
            self.digits_arr[g].astype(np.int64),
        )


@dataclass
class PrimeExperimentData:
    """Container holding Train/Val/OOD splits and metadata."""

    train: PrimeSplitView
    val: PrimeSplitView
    test_ood: PrimeSplitView
    base: int
    d_max: int
    n_total: int
    encoder: BlindIndexEncoder
    position_weights: torch.Tensor
    digit_change_rates: np.ndarray
    boundary_fraction: float
    streaming: bool
    unseen_ood_classes: dict[str, list[int]]


def _prepare_streaming_cache(config: ExperimentConfig) -> tuple[Path, int, int, float, np.ndarray]:
    """Generate/load primes and digit targets into compact disk-backed binary memmaps."""
    source_tag = (
        f"file_{Path(config.primes_path).name}" if config.primes_path else f"sieve_n{config.n_primes}"
    )
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", source_tag)
    cache_subdir = Path(config.cache_dir) / f"{safe_tag}_b{config.base}_n{config.n_primes}"
    cache_subdir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_subdir / "meta.json"

    primes_bin = cache_subdir / "primes.bin"
    digits_bin = cache_subdir / "digits.bin"
    lengths_bin = cache_subdir / "lengths.bin"
    boundary_bin = cache_subdir / "boundary.bin"

    if meta_path.exists() and primes_bin.exists() and digits_bin.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("base") == config.base
            and meta.get("n_primes_req") == config.n_primes
            and meta.get("d_max_req") == config.d_max
        ):
            return (
                cache_subdir,
                int(meta["n_total"]),
                int(meta["d_max"]),
                float(meta["boundary_fraction"]),
                np.array(meta["change_rates"], dtype=np.float64),
            )

    if config.primes_path:
        n_total = load_primes_from_path_to_bin(
            Path(config.primes_path), primes_bin, max_primes=config.n_primes
        )
    else:
        n_total = generate_primes_segmented_to_bin(config.n_primes, primes_bin)

    primes_mm = np.memmap(primes_bin, dtype=np.int64, mode="r", shape=(n_total,))
    max_prime = int(primes_mm[-1])
    required_d_max = infer_required_d_max(max_prime, config.base)
    d_max = required_d_max if config.d_max is None else max(config.d_max, required_d_max)

    digits_mm = np.memmap(digits_bin, dtype=np.uint8, mode="w+", shape=(n_total, d_max))
    lengths_mm = np.memmap(lengths_bin, dtype=np.uint8, mode="w+", shape=(n_total,))
    boundary_mm = np.memmap(boundary_bin, dtype=np.uint8, mode="w+", shape=(n_total,))

    train_end = int(0.80 * n_total)
    chunk_size = 500_000
    boundary_count = 0
    train_change_counts = np.zeros(d_max, dtype=np.int64)
    prev_prime: Optional[int] = None
    prev_len: Optional[int] = None
    prev_train_digits: Optional[np.ndarray] = None

    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        p_chunk = np.asarray(primes_mm[start:end], dtype=np.int64)
        d_chunk, l_chunk = encode_base_digits(p_chunk, config.base, d_max, dtype=np.uint8)
        digits_mm[start:end] = d_chunk
        lengths_mm[start:end] = l_chunk

        b_chunk = np.zeros(len(p_chunk), dtype=np.uint8)
        if len(p_chunk) > 1:
            len_jump = l_chunk[1:] > l_chunk[:-1]
            carry = (p_chunk[1:] // (config.base * config.base)) != (
                p_chunk[:-1] // (config.base * config.base)
            )
            b_chunk[1:] = (len_jump | carry).astype(np.uint8)
        if prev_prime is not None and prev_len is not None:
            first_jump = int(l_chunk[0]) > prev_len
            first_carry = (int(p_chunk[0]) // (config.base * config.base)) != (
                prev_prime // (config.base * config.base)
            )
            b_chunk[0] = 1 if (first_jump or first_carry) else 0
        boundary_mm[start:end] = b_chunk
        boundary_count += int(np.sum(b_chunk))

        # Accumulate digit change rates strictly within train split
        if start < train_end:
            tr_end = min(end, train_end) - start
            tr_d = d_chunk[:tr_end]
            if len(tr_d) > 1:
                train_change_counts += np.sum(tr_d[1:] != tr_d[:-1], axis=0)
            if prev_train_digits is not None and tr_end > 0:
                train_change_counts += (tr_d[0] != prev_train_digits).astype(np.int64)
            if tr_end > 0:
                prev_train_digits = tr_d[-1].copy()

        prev_prime = int(p_chunk[-1])
        prev_len = int(l_chunk[-1])

    digits_mm.flush()
    lengths_mm.flush()
    boundary_mm.flush()

    change_rates = train_change_counts / float(max(train_end - 1, 1))
    boundary_fraction = boundary_count / float(n_total)

    meta = {
        "base": config.base,
        "n_primes_req": config.n_primes,
        "d_max_req": config.d_max,
        "n_total": n_total,
        "d_max": d_max,
        "boundary_fraction": boundary_fraction,
        "change_rates": change_rates.tolist(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return cache_subdir, n_total, d_max, boundary_fraction, change_rates


def _load_compact_to_gpu(
    primes_arr: np.ndarray,
    digits_arr: np.ndarray,
    lengths_arr: np.ndarray,
    boundary_arr: np.ndarray,
    n_total: int,
    d_max: int,
    device: torch.device,
    chunk_size: int = 2_000_000,
) -> dict[str, torch.Tensor]:
    """Copy compact memmap arrays into GPU VRAM in chunks (0.75 GB for 50M primes)."""
    max_prime = int(primes_arr[-1])
    p_torch_dtype = torch.int32 if max_prime < 2_000_000_000 else torch.int64
    p_np_dtype = np.int32 if max_prime < 2_000_000_000 else np.int64

    gpu_primes = torch.empty((n_total,), dtype=p_torch_dtype, device=device)
    gpu_digits = torch.empty((n_total, d_max), dtype=torch.uint8, device=device)
    gpu_lengths = torch.empty((n_total,), dtype=torch.uint8, device=device)
    gpu_boundary = torch.empty((n_total,), dtype=torch.uint8, device=device)

    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        gpu_primes[start:end] = torch.from_numpy(np.asarray(primes_arr[start:end], dtype=p_np_dtype)).to(device)
        gpu_digits[start:end] = torch.from_numpy(np.asarray(digits_arr[start:end], dtype=np.uint8)).to(device)
        gpu_lengths[start:end] = torch.from_numpy(np.asarray(lengths_arr[start:end], dtype=np.uint8)).to(device)
        gpu_boundary[start:end] = torch.from_numpy(np.asarray(boundary_arr[start:end], dtype=np.uint8)).to(device)

    return {
        "primes": gpu_primes,
        "digits": gpu_digits,
        "lengths": gpu_lengths,
        "boundary": gpu_boundary,
    }


def _build_interleaved_indices(n_total: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition [0, n_total) into blocked 80/10/10 interleaved splits across the full prime range."""
    block_size = min(1000, max(10, n_total // 200))
    all_idx = np.arange(n_total, dtype=np.int64)
    bucket = (all_idx // block_size) % 10
    return all_idx[bucket < 8], all_idx[bucket == 8], all_idx[bucket == 9]


def _detect_unseen_ood_classes(
    train_split: PrimeSplitView,
    ood_split: PrimeSplitView,
    d_max: int,
) -> dict[str, list[int]]:
    """Detect digit/length classes present in OOD split that never appeared in Train."""
    def sample_digits_and_lens(split: PrimeSplitView, cap: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
        n = len(split)
        step = max(n // cap, 1)
        loc = np.arange(0, n, step, dtype=np.int64)
        g_idx = split._resolve_g_idx_np(loc)
        if split.gpu_tensors is not None:
            g_t = torch.from_numpy(g_idx).to(split.gpu_tensors["digits"].device)
            dig = split.gpu_tensors["digits"][g_t].cpu().numpy()
            ln = split.gpu_tensors["lengths"][g_t].cpu().numpy()
            return dig, ln
        assert split.digits_arr is not None and split.lengths_arr is not None
        return np.asarray(split.digits_arr[g_idx]), np.asarray(split.lengths_arr[g_idx])

    tr_d, tr_l = sample_digits_and_lens(train_split)
    ood_d, ood_l = sample_digits_and_lens(ood_split)
    unseen: dict[str, list[int]] = {}
    missing_len = sorted(set(ood_l.tolist()) - set(tr_l.tolist()))
    if missing_len:
        unseen["length"] = [int(x) for x in missing_len]
    for k in range(d_max):
        missing = sorted(set(ood_d[:, k].tolist()) - set(tr_d[:, k].tolist()))
        if missing:
            unseen[f"d_{k}"] = [int(x) for x in missing]
    return unseen


def build_datasets(
    config: ExperimentConfig,
    target_device: Optional[torch.device] = None,
) -> PrimeExperimentData:
    """Generate or load primes, construct Train/Val/OOD splits, and configure Phi(n)."""
    streaming = config.is_streaming()
    use_interleaved = config.split_mode == "interleaved"

    if streaming:
        cache_subdir, n_total, d_max, boundary_fraction, change_rates = _prepare_streaming_cache(
            config
        )
        primes_arr: Optional[np.ndarray] = np.memmap(
            cache_subdir / "primes.bin", dtype=np.int64, mode="r", shape=(n_total,)
        )
        digits_arr: Optional[np.ndarray] = np.memmap(
            cache_subdir / "digits.bin", dtype=np.uint8, mode="r", shape=(n_total, d_max)
        )
        lengths_arr: Optional[np.ndarray] = np.memmap(
            cache_subdir / "lengths.bin", dtype=np.uint8, mode="r", shape=(n_total,)
        )
        boundary_arr: Optional[np.ndarray] = np.memmap(
            cache_subdir / "boundary.bin", dtype=np.uint8, mode="r", shape=(n_total,)
        )

        gpu_tensors: Optional[dict[str, torch.Tensor]] = None
        if config.preload_gpu and target_device is not None and target_device.type == "cuda":
            assert primes_arr is not None and digits_arr is not None
            assert lengths_arr is not None and boundary_arr is not None
            gpu_tensors = _load_compact_to_gpu(
                primes_arr, digits_arr, lengths_arr, boundary_arr, n_total, d_max, target_device
            )
            primes_arr = digits_arr = lengths_arr = boundary_arr = None
        elif config.preload_ram:
            max_p = int(primes_arr[-1])
            p_dtype = np.int32 if max_p < 2_000_000_000 else np.int64
            primes_arr = np.asarray(primes_arr, dtype=p_dtype).copy()
            digits_arr = np.asarray(digits_arr, dtype=np.uint8).copy()
            lengths_arr = np.asarray(lengths_arr, dtype=np.uint8).copy()
            boundary_arr = np.asarray(boundary_arr, dtype=np.uint8).copy()

        train_end = int(0.80 * n_total)
        val_end = int(0.90 * n_total)

        encoder = BlindIndexEncoder(
            base=config.base,
            d_max=d_max,
            num_log_periods=config.num_log_periods,
            max_log_period=config.max_log_period,
        )
        encoder.fit_pnt_stats_from_range(4, n_total if use_interleaved else train_end)
        pos_weights_np = compute_position_weights_from_rates(
            change_rates, config.position_balance_alpha
        )

        if use_interleaved:
            tr_idx, va_idx, te_idx = _build_interleaved_indices(n_total)
        else:
            tr_idx = va_idx = te_idx = None

        def make_stream_split(lo: int, hi: int, r_idx: Optional[np.ndarray]) -> PrimeSplitView:
            return PrimeSplitView(
                start=lo,
                end=hi,
                primes_arr=primes_arr,
                digits_arr=digits_arr,
                lengths_arr=lengths_arr,
                boundary_arr=boundary_arr,
                boundary_boost=config.boundary_boost,
                encoder=encoder,
                standardize_pnt=config.standardize_pnt_features,
                precomputed_features=None,
                gpu_tensors=gpu_tensors,
                row_indices=r_idx,
                include_wheel_targets=config.use_wheel_exceptions,
            )

        train_sp = make_stream_split(0, train_end, tr_idx)
        val_sp = make_stream_split(train_end, val_end, va_idx)
        ood_sp = make_stream_split(val_end, n_total, te_idx)
        unseen = _detect_unseen_ood_classes(train_sp, ood_sp, d_max)

        return PrimeExperimentData(
            train=train_sp,
            val=val_sp,
            test_ood=ood_sp,
            base=config.base,
            d_max=d_max,
            n_total=n_total,
            encoder=encoder,
            position_weights=torch.from_numpy(pos_weights_np),
            digit_change_rates=change_rates,
            boundary_fraction=boundary_fraction,
            streaming=True,
            unseen_ood_classes=unseen,
        )

    # In-RAM precomputed Phi(n) path (fast for < 1M primes)
    indices, primes = generate_primes_after_5(config.n_primes)
    n_total = len(primes)
    required_d_max = infer_required_d_max(int(primes[-1]), config.base)
    d_max = required_d_max if config.d_max is None else max(config.d_max, required_d_max)

    digits, lengths = encode_base_digits(primes, config.base, d_max, dtype=np.uint8)
    boundary_mask = compute_boundary_mask(primes, lengths, config.base).astype(np.uint8)

    train_end = int(0.80 * n_total)
    val_end = int(0.90 * n_total)

    if use_interleaved:
        tr_idx, va_idx, te_idx = _build_interleaved_indices(n_total)
    else:
        tr_idx = va_idx = te_idx = None

    encoder = BlindIndexEncoder(
        base=config.base,
        d_max=d_max,
        num_log_periods=config.num_log_periods,
        max_log_period=config.max_log_period,
    )
    encoder.fit_pnt_stats(indices[tr_idx] if tr_idx is not None else indices[:train_end])
    phi = encoder.transform(indices, standardize_pnt=config.standardize_pnt_features)

    if train_end > 1:
        change_rates = np.mean(digits[1:train_end] != digits[: train_end - 1], axis=0)
    else:
        change_rates = np.ones(d_max, dtype=np.float64)
    pos_weights_np = compute_position_weights_from_rates(
        change_rates, config.position_balance_alpha
    )

    def make_ram_split(lo: int, hi: int, r_idx: Optional[np.ndarray]) -> PrimeSplitView:
        feats = torch.from_numpy(phi[r_idx] if r_idx is not None else phi[lo:hi])
        return PrimeSplitView(
            start=lo,
            end=hi,
            primes_arr=primes,
            digits_arr=digits,
            lengths_arr=lengths,
            boundary_arr=boundary_mask,
            boundary_boost=config.boundary_boost,
            encoder=encoder,
            standardize_pnt=config.standardize_pnt_features,
            precomputed_features=feats,
            row_indices=r_idx,
            include_wheel_targets=config.use_wheel_exceptions,
        )

    train_sp = make_ram_split(0, train_end, tr_idx)
    val_sp = make_ram_split(train_end, val_end, va_idx)
    ood_sp = make_ram_split(val_end, n_total, te_idx)
    unseen = _detect_unseen_ood_classes(train_sp, ood_sp, d_max)

    return PrimeExperimentData(
        train=train_sp,
        val=val_sp,
        test_ood=ood_sp,
        base=config.base,
        d_max=d_max,
        n_total=n_total,
        encoder=encoder,
        position_weights=torch.from_numpy(pos_weights_np),
        digit_change_rates=change_rates,
        boundary_fraction=float(np.mean(boundary_mask)),
        streaming=False,
        unseen_ood_classes=unseen,
    )
