# Blind Index-to-Digit Prime Generator (`BlindPrimeEigenNet`)

An experimental PyTorch pipeline for training and spectrally probing a **strictly blind** neural network that predicts both the active digit length `L(n)` and every base-`B` digit `d_0, d_1, ..., d_{D-1}` (LSB-first) of the `n`-th prime `p_n` **from the index `n` alone**—with zero autoregressive context, no `p_{n-1}` inputs, and zero cross-head communication at inference time.

---

## Project Structure

- `config.py` — `ExperimentConfig` dataclass and CLI parser (`base`, `n_primes`, `primes_path`, `streaming`, `amp`, `mode`, training & diagnostic flags).
- `dataset.py` — Fast in-RAM odd sieve (for `<1M` primes), low-RAM segmented sieve + GitHub CSV/TXT multi-file loader (`--primes_path`), disk-backed `memmap` cache (`data_cache/`), on-the-fly PyTorch `Phi(n)` (`encode_torch`), boundary/carry sample weight boosting (`2.5x`), inverse transition-rate column balancing, and strict `80% / 10% / 10%` Train / Val / OOD Test index splits.
- `model.py` — `BlindPrimeEigenNet` with `spectral_probe` (direct linear or 1-hidden-layer eigenstate probe) and `deep_blind` (residual SiLU/LayerNorm MLP trunk) branching into `D_max + 1` isolated heads.
- `diagnostics.py` — Weight velocity `||W_k(t) - W_k(t-1)||_2`, SVD & magnitude Shannon entropy, top-5 dominant input features/periods `P` per digit head, per-position & OOD accuracy, consecutive/shared-prefix collision rates, CSV/JSON logging, and matplotlib plots.
- `train.py` — Training loop with AdamW, cosine LR annealing, optional FP16 `--amp` on CUDA, optional training-only soft reconstruction regularizer (`--use_recon_loss`), checkpointing, and OOD evaluation summary.

---

## Quick Start

### 1. Linear Spectral Eigenstate Probe (Base 10, 500,000 primes)
```bash
python train.py --base 10 --mode spectral_probe
```

### 2. Compare Number Bases (Base 6, Base 12, Base 30 Wheel Base)
```bash
python train.py --base 6  --mode spectral_probe --epochs 30 --diag_every 5
python train.py --base 12 --mode spectral_probe --epochs 30 --diag_every 5
python train.py --base 30 --mode spectral_probe --epochs 30 --diag_every 5
```

### 3. Scaling to 50,000,000 Primes on Low-RAM / GTX 1650 (4 GB VRAM)
Streaming mode (`--streaming`, auto-enabled when `n_primes >= 1_000_000` or `--primes_path` is set) stores compact `uint8`/`int64` arrays in `data_cache/` (~950 MB on disk) and computes `Phi(n)` on-the-fly per batch so system RAM stays under ~1 GB.

**Option A — Segmented Sieve (no download needed):**
```bash
python train.py --base 10 --n_primes 50000000 --mode spectral_probe --batch_size 4096 --epochs 15 --diag_every 3 --amp
```

**Option B — Using a local copy of [`CellEight/50-Million-Primes`](https://github.com/CellEight/50-Million-Primes):**
```bash
git clone https://github.com/CellEight/50-Million-Primes.git
python train.py --primes_path ./50-Million-Primes --n_primes 50000000 --base 10 --mode spectral_probe --batch_size 4096 --epochs 15 --diag_every 3 --amp
```

*(Ensure a CUDA-enabled PyTorch build is installed to run on GTX 1650 rather than CPU.)*

---

## Generated Outputs

Each run writes to `outputs/<run_name>/`:
- `config.json`, `summary.json`
- `diagnostics.csv`, `diagnostics.json`
- `weight_velocity.png`, `per_digit_accuracy.png`, `eigen_spectrum.png`
- `best_model.pt`, `last_model.pt`
