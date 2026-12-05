"""Spectral weight probing, eigenmode entropy, collision metrics, and plotting."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import BlindIndexEncoder, PrimeSplitView
from model import BlindPrimeEigenNet


@torch.no_grad()
def evaluate_split(
    model: BlindPrimeEigenNet,
    split: PrimeSplitView,
    batch_size: int,
    device: torch.device,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Evaluate per-position accuracy, exact prime match, and prefix collision rates."""
    model.eval()
    n_items = len(split) if (max_samples is None or max_samples <= 0) else min(len(split), max_samples)

    d_max = model.d_max
    pred_digits_list: list[np.ndarray] = []
    pred_len_list: list[np.ndarray] = []
    wheel_slot_correct = 0
    exc_jump_correct = 0
    wheel_total = 0

    for phi_b, _, _, _, _, wheel_b in split.iter_batches(
        batch_size=batch_size, shuffle=False, device=device, max_samples=n_items
    ):
        len_logits, dig_logits, aux = model.forward_with_aux(phi_b)
        pred_len_list.append(len_logits.argmax(dim=-1).cpu().numpy().astype(np.uint8))
        pred_digits_list.append(dig_logits.argmax(dim=-1).cpu().numpy().astype(np.uint8))
        if wheel_b is not None and "wheel_slot" in aux:
            w_slot_true, exc_jump_true, _ = wheel_b
            wheel_slot_correct += int((aux["wheel_slot"].argmax(dim=-1) == w_slot_true).sum().item())
            exc_jump_correct += int((aux["exc_jump"].argmax(dim=-1) == exc_jump_true).sum().item())
            wheel_total += int(w_slot_true.numel())

    pred_len = np.concatenate(pred_len_list, axis=0)
    pred_digits = np.concatenate(pred_digits_list, axis=0)
    primes_np, true_digits, true_len = split.get_targets_slice(n_items)

    length_acc = float(np.mean(pred_len == true_len))
    per_digit_acc = [
        float(np.mean(pred_digits[:, k] == true_digits[:, k])) for k in range(d_max)
    ]
    exact_prime_acc = float(
        np.mean((pred_len == true_len) & np.all(pred_digits == true_digits, axis=1))
    )

    if n_items > 1:
        same_pred = (pred_len[1:] == pred_len[:-1]) & np.all(
            pred_digits[1:] == pred_digits[:-1], axis=1
        )
        consec_dup_rate = float(np.mean(same_pred))

        shared_prefix_mask = (primes_np[1:] // model.base) == (primes_np[:-1] // model.base)
        num_shared_prefix = int(np.sum(shared_prefix_mask))
        if num_shared_prefix > 0:
            shared_prefix_dup_rate = float(np.mean(same_pred[shared_prefix_mask]))
        else:
            shared_prefix_dup_rate = 0.0
    else:
        consec_dup_rate = 0.0
        shared_prefix_dup_rate = 0.0
        num_shared_prefix = 0

    res = {
        "n_samples": int(n_items),
        "length_acc": length_acc,
        "per_digit_acc": per_digit_acc,
        "mean_digit_acc": float(np.mean(per_digit_acc)),
        "exact_prime_acc": exact_prime_acc,
        "consec_dup_rate": consec_dup_rate,
        "shared_prefix_dup_rate": shared_prefix_dup_rate,
        "num_shared_prefix_pairs": num_shared_prefix,
    }
    if wheel_total > 0:
        res["wheel_slot_acc"] = wheel_slot_correct / wheel_total
        res["exc_jump_acc"] = exc_jump_correct / wheel_total
    return res


def _shannon_entropy_and_norm(probs: np.ndarray) -> tuple[float, float]:
    probs = probs[probs > 0]
    if len(probs) <= 1:
        return 0.0, 0.0
    h = float(-np.sum(probs * np.log(probs)))
    h_norm = h / math.log(len(probs))
    return h, float(min(max(h_norm, 0.0), 1.0))


def compute_weight_spectral_metrics(
    current_weights: dict[str, torch.Tensor],
    prev_weights: dict[str, torch.Tensor],
) -> dict[str, dict[str, Any]]:
    """Compute weight velocity, SVD singular value entropy, and squared magnitude entropy."""
    metrics: dict[str, dict[str, Any]] = {}
    for head_name, w_cur in current_weights.items():
        w = w_cur.detach().float().cpu()
        w_prev = prev_weights[head_name].detach().float().cpu()
        velocity = float(torch.linalg.norm(w - w_prev).item())
        fro_norm = float(torch.linalg.norm(w).item())

        svals = torch.linalg.svdvals(w).numpy()
        s_sum = float(np.sum(svals))
        p_svd = svals / (s_sum + 1e-12)
        h_svd, h_svd_norm = _shannon_entropy_and_norm(p_svd)
        norm_svals = (svals / (svals[0] + 1e-12)).tolist() if len(svals) > 0 else []

        w_sq = (w.reshape(-1).numpy()) ** 2
        p_mag = w_sq / (float(np.sum(w_sq)) + 1e-12)
        h_mag, h_mag_norm = _shannon_entropy_and_norm(p_mag)

        metrics[head_name] = {
            "velocity_l2": velocity,
            "fro_norm": fro_norm,
            "svd_entropy": h_svd,
            "svd_entropy_norm": h_svd_norm,
            "mag_entropy": h_mag,
            "mag_entropy_norm": h_mag_norm,
            "normalized_singular_values": norm_svals,
        }
    return metrics


def compute_top_dominant_features(
    model: BlindPrimeEigenNet,
    encoder: BlindIndexEncoder,
    probe_batch: torch.Tensor,
    device: torch.device,
    top_k: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Identify top-k input features/periods P driving each head."""
    model.eval()
    results: dict[str, list[dict[str, Any]]] = {}

    if model.is_direct_linear_probe():
        weights = model.get_head_weight_matrices()
        for head_name, w in weights.items():
            col_norms = torch.linalg.norm(w.float().cpu(), dim=0).numpy()
            results[head_name] = _rank_top_features(col_norms, encoder, top_k)
        return results

    x = probe_batch.to(device).detach().requires_grad_(True)
    len_logits, dig_logits, aux = model.forward_with_aux(x)

    head_tensors: list[tuple[str, torch.Tensor]] = [("length", len_logits)]
    for k in range(model.d_max):
        head_tensors.append((f"d_{k}", dig_logits[:, k, :]))
    if "wheel_slot" in aux:
        head_tensors.append(("wheel_slot", aux["wheel_slot"]))
    if "exc_jump" in aux:
        head_tensors.append(("exc_jump", aux["exc_jump"]))
    if "exc_drift" in aux:
        head_tensors.append(("exc_drift", aux["exc_drift"].unsqueeze(-1)))

    for head_name, logits in head_tensors:
        model.zero_grad(set_to_none=True)
        if x.grad is not None:
            x.grad.zero_()
        energy = torch.logsumexp(logits, dim=-1).sum()
        grad = torch.autograd.grad(energy, x, retain_graph=True)[0]
        importance = torch.sqrt(torch.mean(grad.detach() ** 2, dim=0)).cpu().numpy()
        results[head_name] = _rank_top_features(importance, encoder, top_k)

    return results


def _rank_top_features(
    scores: np.ndarray,
    encoder: BlindIndexEncoder,
    top_k: int,
) -> list[dict[str, Any]]:
    idx_sorted = np.argsort(-scores)[:top_k]
    ranked = []
    for idx in idx_sorted:
        i = int(idx)
        ranked.append(
            {
                "feature": encoder.names[i],
                "group": encoder.groups[i],
                "period": encoder.periods[i],
                "weight_score": float(scores[i]),
            }
        )
    return ranked


class SpectralDiagnosticsTracker:
    """Tracks weight velocity, spectral entropy, dominant frequencies, and generates plots."""

    def __init__(
        self,
        model: BlindPrimeEigenNet,
        encoder: BlindIndexEncoder,
        run_dir: Path,
        val_probe_features: torch.Tensor,
    ):
        self.encoder = encoder
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.val_probe_features = val_probe_features[:512].clone()

        self.prev_weights = model.get_head_weight_matrices()
        self.history: list[dict[str, Any]] = []
        self.csv_path = self.run_dir / "diagnostics.csv"
        self.json_path = self.run_dir / "diagnostics.json"
        self._csv_header_written = False

    def record(
        self,
        epoch: int,
        train_loss: float,
        model: BlindPrimeEigenNet,
        train_metrics: dict[str, Any],
        val_metrics: dict[str, Any],
        ood_metrics: dict[str, Any],
        device: torch.device,
    ) -> dict[str, Any]:
        """Compute, log, persist, and plot diagnostics for the current epoch."""
        cur_weights = model.get_head_weight_matrices()
        spectral = compute_weight_spectral_metrics(cur_weights, self.prev_weights)
        self.prev_weights = cur_weights

        top_features = compute_top_dominant_features(
            model, self.encoder, self.val_probe_features, device=device, top_k=5
        )

        snapshot = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train": train_metrics,
            "val": val_metrics,
            "ood": ood_metrics,
            "spectral": spectral,
            "top_features": top_features,
        }
        self.history.append(snapshot)
        self._append_csv(snapshot, model.d_max)
        self._save_json()
        self._generate_plots(model.d_max)
        return snapshot

    def _append_csv(self, snap: dict[str, Any], d_max: int) -> None:
        row: dict[str, Any] = {
            "epoch": snap["epoch"],
            "train_loss": snap["train_loss"],
            "train_len_acc": snap["train"]["length_acc"],
            "val_len_acc": snap["val"]["length_acc"],
            "ood_len_acc": snap["ood"]["length_acc"],
            "train_mean_digit_acc": snap["train"]["mean_digit_acc"],
            "val_mean_digit_acc": snap["val"]["mean_digit_acc"],
            "ood_mean_digit_acc": snap["ood"]["mean_digit_acc"],
            "val_exact_prime_acc": snap["val"]["exact_prime_acc"],
            "ood_exact_prime_acc": snap["ood"]["exact_prime_acc"],
            "val_consec_dup_rate": snap["val"]["consec_dup_rate"],
            "ood_consec_dup_rate": snap["ood"]["consec_dup_rate"],
            "val_shared_prefix_dup_rate": snap["val"]["shared_prefix_dup_rate"],
            "ood_shared_prefix_dup_rate": snap["ood"]["shared_prefix_dup_rate"],
        }
        for k in range(d_max):
            row[f"train_d{k}_acc"] = snap["train"]["per_digit_acc"][k]
            row[f"val_d{k}_acc"] = snap["val"]["per_digit_acc"][k]
            row[f"ood_d{k}_acc"] = snap["ood"]["per_digit_acc"][k]

        for head_name, sp in snap["spectral"].items():
            row[f"{head_name}_vel"] = sp["velocity_l2"]
            row[f"{head_name}_svd_ent_norm"] = sp["svd_entropy_norm"]
            row[f"{head_name}_mag_ent_norm"] = sp["mag_entropy_norm"]

        write_header = not self._csv_header_written
        mode = "w" if write_header else "a"
        with self.csv_path.open(mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
                self._csv_header_written = True
            writer.writerow(row)

    def _save_json(self) -> None:
        with self.json_path.open("w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

    def _generate_plots(self, d_max: int) -> None:
        if not self.history:
            return
        epochs = [h["epoch"] for h in self.history]
        head_names = ["length"] + [f"d_{k}" for k in range(d_max)]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        for name in head_names:
            vel = [h["spectral"][name]["velocity_l2"] for h in self.history]
            ent = [h["spectral"][name]["svd_entropy_norm"] for h in self.history]
            ax1.plot(epochs, vel, marker="o", linewidth=1.6, label=name)
            ax2.plot(epochs, ent, marker="s", linewidth=1.6, label=name)

        ax1.set_title("Weight Velocity ||W_k(t) - W_k(t-1)||_2")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("L2 Velocity")
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=8, ncol=2)

        ax2.set_title("Normalized SVD Spectral Entropy per Head")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Normalized Entropy (0=sharp lock, 1=diffuse)")
        ax2.set_ylim(0.0, 1.05)
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=8, ncol=2)

        fig.tight_layout()
        fig.savefig(self.run_dir / "weight_velocity.png", dpi=150)
        plt.close(fig)

        latest = self.history[-1]
        cols = [f"d_{k}" for k in range(d_max)] + ["length"]
        x_pos = np.arange(len(cols))
        width = 0.26

        train_accs = latest["train"]["per_digit_acc"] + [latest["train"]["length_acc"]]
        val_accs = latest["val"]["per_digit_acc"] + [latest["val"]["length_acc"]]
        ood_accs = latest["ood"]["per_digit_acc"] + [latest["ood"]["length_acc"]]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        ax1.bar(x_pos - width, train_accs, width, label="Train")
        ax1.bar(x_pos, val_accs, width, label="Val")
        ax1.bar(x_pos + width, ood_accs, width, label="OOD Test")
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(cols)
        ax1.set_ylim(0.0, 1.05)
        ax1.set_ylabel("Accuracy")
        ax1.set_title(f"Per-Position Accuracy (Epoch {latest['epoch']})")
        ax1.grid(axis="y", alpha=0.3)
        ax1.legend()

        for k in range(d_max):
            traj = [h["ood"]["per_digit_acc"][k] for h in self.history]
            ax2.plot(epochs, traj, marker="o", linewidth=1.6, label=f"d_{k}")
        len_traj = [h["ood"]["length_acc"] for h in self.history]
        ax2.plot(epochs, len_traj, marker="^", linestyle="--", linewidth=1.8, label="length")
        ax2.set_ylim(0.0, 1.05)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("OOD Test Accuracy")
        ax2.set_title("OOD Digit & Length Accuracy Trajectory")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=8, ncol=2)

        fig.tight_layout()
        fig.savefig(self.run_dir / "per_digit_accuracy.png", dpi=150)
        plt.close(fig)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        for name in head_names:
            svals = latest["spectral"][name]["normalized_singular_values"]
            if svals:
                ax1.plot(range(1, len(svals) + 1), svals, marker="o", linewidth=1.6, label=name)
        ax1.set_title(f"Normalized Singular Value Spectrum (Epoch {latest['epoch']})")
        ax1.set_xlabel("Singular Mode Index")
        ax1.set_ylabel("sigma_i / sigma_1")
        ax1.set_ylim(0.0, 1.05)
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=8, ncol=2)

        svd_ents = [latest["spectral"][name]["svd_entropy_norm"] for name in head_names]
        mag_ents = [latest["spectral"][name]["mag_entropy_norm"] for name in head_names]
        x_h = np.arange(len(head_names))
        ax2.bar(x_h - 0.18, svd_ents, 0.36, label="SVD Entropy (norm)")
        ax2.bar(x_h + 0.18, mag_ents, 0.36, label="Weight Mag Entropy (norm)")
        ax2.set_xticks(x_h)
        ax2.set_xticklabels(head_names, rotation=30, ha="right")
        ax2.set_ylim(0.0, 1.05)
        ax2.set_ylabel("Normalized Shannon Entropy")
        ax2.set_title("Eigenstate Sharpness by Head")
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend()

        fig.tight_layout()
        fig.savefig(self.run_dir / "eigen_spectrum.png", dpi=150)
        plt.close(fig)


def print_diagnostic_summary(snap: dict[str, Any], d_max: int) -> None:
    """Print concise diagnostic summary and top 5 dominant periods per digit head."""
    epoch = snap["epoch"]
    val = snap["val"]
    ood = snap["ood"]
    print(f"\n=== Spectral & Accuracy Diagnostics [Epoch {epoch}] ===")
    print(
        f"Train Loss: {snap['train_loss']:.4f} | "
        f"Val Len: {val['length_acc']:.4f} | OOD Len: {ood['length_acc']:.4f} | "
        f"Val MeanDig: {val['mean_digit_acc']:.4f} | OOD MeanDig: {ood['mean_digit_acc']:.4f} | "
        f"OOD Exact: {ood['exact_prime_acc']:.5f}"
    )
    print(
        f"Collision Rates -> Val ConsecDup: {val['consec_dup_rate']:.4f}, "
        f"SharedPrefixDup: {val['shared_prefix_dup_rate']:.4f} ({val['num_shared_prefix_pairs']} pairs) | "
        f"OOD ConsecDup: {ood['consec_dup_rate']:.4f}, "
        f"SharedPrefixDup: {ood['shared_prefix_dup_rate']:.4f} ({ood['num_shared_prefix_pairs']} pairs)"
    )

    dig_str = " | ".join(
        f"d_{k}: {val['per_digit_acc'][k]:.3f}/{ood['per_digit_acc'][k]:.3f}"
        for k in range(d_max)
    )
    print(f"Per-Digit Acc (Val/OOD): {dig_str}")
    if "wheel_slot_acc" in val:
        print(
            f"Wheel Exceptions (Val/OOD) -> Spoke(mod30): {val['wheel_slot_acc']:.4f}/{ood['wheel_slot_acc']:.4f} | "
            f"ExcJump(49,77..): {val['exc_jump_acc']:.4f}/{ood['exc_jump_acc']:.4f}"
        )

    print("Head Spectral State (Velocity | SVD_Ent_Norm | Mag_Ent_Norm | Top-5 Features):")
    head_order = ["length"] + [f"d_{k}" for k in range(d_max)]
    for aux_name in ("wheel_slot", "exc_jump", "exc_drift"):
        if aux_name in snap["spectral"]:
            head_order.append(aux_name)
    for head_name in head_order:
        sp = snap["spectral"][head_name]
        top_feats = ", ".join(
            f"{item['feature']}({item['weight_score']:.3f})"
            for item in snap["top_features"][head_name]
        )
        print(
            f"  {head_name:>10}: vel={sp['velocity_l2']:.4f} | "
            f"svdH={sp['svd_entropy_norm']:.3f} | magH={sp['mag_entropy_norm']:.3f} | "
            f"top=[{top_feats}]"
        )
