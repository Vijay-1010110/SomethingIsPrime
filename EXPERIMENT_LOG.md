# Experiment Journey & Commit Log (`SomethingIsPrime`)

This log tracks the architectural milestones, git commits, and observed experimental findings across runs of **BlindPrimeEigenNet**.

---

## Commit Timeline

| Commit | Milestone | Key Changes |
| :--- | :--- | :--- |
| `24234e2` | **Initial Blind Spectral Pipeline** | Implemented `config.py`, `dataset.py` (odd sieve `>= 7`, `Phi(n)` multi-scale harmonic/phase encoder, `2.5x` boundary boost), `model.py` (`spectral_probe` + `deep_blind`), `diagnostics.py` (SVD/mag entropy, weight velocity, top-5 periods, plots), and `train.py` (`--use_recon_loss`). |
| `97bfcaa` | **50M-Prime GPU VRAM Scaling** | Added `--preload_gpu` (`~750 MB` VRAM for 50M primes), `--preload_ram`, disk-backed `memmap` streaming, GitHub CSV loader (`--primes_path`), and native `float32` trig fastpath in `encode_torch` (~3.16M primes/sec on Colab T4). |
| `b2bf252` | **Standalone Inference & Residue Testing** | Added `infer.py` to test arbitrary indices `n`, contiguous slices (collision check), primality verification, `mod 30` wheel residue, and per-column LSB hits on saved checkpoints. |
| `b99d46e` | **Multi-Base & Wheel-Exception (`49, 77, 91...`)** | Added `compare_bases.py` (`Base 6, 10, 12, 30`), `--use_wheel_exceptions` auxiliary heads (`wheel_slot`, `exc_jump`, `exc_drift`), unseen OOD class warnings, and `--split_mode interleaved` option. |
| *(current)* | **Run Preservation & Journey Tracking** | Auto-versioned `resolve_run_dir()` (`_v2`, `_v3`, ...) so prior checkpoints are never overwritten, automatic `outputs/experiment_history.csv` + `.jsonl` logging with `git_commit`, and `EXPERIMENT_LOG.md`. |

---

## Recorded Experimental Findings (Colab T4, `n_primes = 50,000,000`, Base 10, `sequential` 80/10/10)

### Run 1 — `spectral_probe` (`14,454` params, 15 epochs)
- **Accuracy:** `Val Len: 1.0000`, `OOD Len: 1.0000`, `Val MeanDig: 0.0858`, `OOD MeanDig: 0.1037`, `d_0` Val/OOD: `0.252 / 0.251`, `OOD Exact: 0.00000`.
- **Spectral State:**
  - `d_0` locked sharpest (`svdH = 0.417`), hitting the theoretical `1/4 = 0.25` blind Base-10 ceiling over `{1, 3, 7, 9}`.
  - Middle digits `d_1..d_5` stayed near uniform (`~0.09–0.11`, `svdH = 0.676–0.846`).
  - Upper digits `d_6..d_8` locked onto `pnt_ln_n`, `pnt_ln_ln_n`, and `index_digit_col5..7` (`magH = 0.438–0.518`).

### Run 2 — `deep_blind` (`2,861,795` params, `--use_recon_loss`)
- **Accuracy (Epoch 3 `best_model.pt` / Epoch 12):**
  - `Val Len: 1.0000`, `OOD Len: 1.0000`
  - Epoch 3 checkpoint: `val_mean_digit_acc = 0.2514`
  - Epoch 12 snapshot: `Train Loss: 0.3096`, `Val MeanDig: 0.2306`, `OOD MeanDig: 0.1152`, `d_0: 0.252/0.251`, `d_1: 0.099/0.100`, `d_2: 0.101/0.101`, `d_3: 0.235/0.145`.
- **Key Insights Discovered:**
  1. **Cross-Entropy Mode Collapse (`...301`):** Under blind uncertainty on `d_0` (`{1,3,7,9}`) and `d_1, d_2` (`0..9`), `argmax` picks a single constant suffix (`301`) across OOD samples, driving consecutive collision rate to `0.886`.
  2. **Unseen Leading Digit Classes on Sequential 80/10/10:** Train (`n <= 40M`, `p <= 776.5M`) never contains `d_8 = 8` or `d_8 = 9`, capping sequential OOD predictions around `771M` instead of `982M`. Led directly to adding unseen-class warnings, `--split_mode interleaved`, and Base-30 wheel-exception supervision.

---

## Automatic Run Preservation
- Every `train.py` run auto-tags its directory (`base{B}_{mode}_n{N}[_interleaved][_wheel][_recon][_v2]`) so **previous checkpoints (`best_model.pt`, `last_model.pt`) and plots are never overwritten**.
- Every finished run appends a row with `timestamp_utc`, `git_commit`, config flags, and OOD/spectral metrics to `outputs/experiment_history.csv` and `outputs/experiment_history.jsonl`.
- In Colab, back up `outputs/` to Google Drive so runs survive runtime disconnects:
  ```python
  from google.colab import drive
  drive.mount('/content/drive')
  !cp -rn /content/SomethingIsPrime/outputs /content/drive/MyDrive/SomethingIsPrime_outputs
  ```
