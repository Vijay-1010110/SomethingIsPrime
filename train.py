"""Main training loop, evaluation, and checkpointing for BlindPrimeEigenNet."""

from __future__ import annotations

import csv
import datetime
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import ExperimentConfig, parse_args
from dataset import PrimeExperimentData, build_datasets
from diagnostics import (
    SpectralDiagnosticsTracker,
    evaluate_split,
    print_diagnostic_summary,
)
from model import BlindPrimeEigenNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_blind_loss(
    length_logits: torch.Tensor,
    digit_logits: torch.Tensor,
    target_digits: torch.Tensor,
    target_lengths: torch.Tensor,
    sample_weights: torch.Tensor,
    ln_primes: torch.Tensor,
    position_weights: torch.Tensor,
    base: int,
    use_recon_loss: bool,
    recon_loss_weight: float,
    digit_values: torch.Tensor,
    base_powers_f64: torch.Tensor,
    aux_logits: dict[str, torch.Tensor] | None = None,
    wheel_targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    wheel_loss_weight: float = 0.25,
) -> tuple[torch.Tensor, float, float]:
    """Compute position-balanced, boundary-boosted CE loss + optional recon & wheel-exception losses."""
    len_ce = F.cross_entropy(length_logits.float(), target_lengths, reduction="none")
    weighted_len_ce = torch.mean(len_ce * sample_weights)

    d_max = digit_logits.shape[1]
    weighted_dig_ce = torch.zeros((), device=digit_logits.device, dtype=torch.float32)
    dig_f32 = digit_logits.float()
    for k in range(d_max):
        ce_k = F.cross_entropy(dig_f32[:, k, :], target_digits[:, k], reduction="none")
        weighted_dig_ce = weighted_dig_ce + position_weights[k] * torch.mean(ce_k * sample_weights)

    total_ce = (weighted_len_ce + weighted_dig_ce) / (1.0 + torch.sum(position_weights))

    recon_val = 0.0
    total_loss = total_ce
    if use_recon_loss:
        probs = F.softmax(dig_f32, dim=-1)
        expected_digits = torch.sum(probs * digit_values.view(1, 1, base), dim=-1)
        expected_p = torch.sum(expected_digits.double() * base_powers_f64.view(1, d_max), dim=-1)
        log_expected_p = torch.log(torch.clamp(expected_p, min=1.0)).float()
        recon = F.smooth_l1_loss(log_expected_p, ln_primes)
        total_loss = total_loss + recon_loss_weight * recon
        recon_val = float(recon.item())

    if aux_logits and wheel_targets is not None:
        w_slot_t, exc_jump_t, log_cum_t = wheel_targets
        slot_loss = F.cross_entropy(aux_logits["wheel_slot"].float(), w_slot_t)
        jump_loss = F.cross_entropy(aux_logits["exc_jump"].float(), exc_jump_t)
        drift_loss = F.smooth_l1_loss(aux_logits["exc_drift"].float(), log_cum_t)
        total_loss = total_loss + wheel_loss_weight * (slot_loss + jump_loss + 0.5 * drift_loss)

    return total_loss, float(total_ce.item()), recon_val


def decode_digits_to_int(digits: np.ndarray, length: int, base: int) -> int:
    val = 0
    power = 1
    for k in range(length):
        val += int(digits[k]) * power
        power *= base
    return val


@torch.no_grad()
def sample_ood_predictions(
    model: BlindPrimeEigenNet,
    data: PrimeExperimentData,
    device: torch.device,
    count: int = 8,
) -> list[dict]:
    """Sample qualitative OOD prime predictions for inspection."""
    model.eval()
    test_ds = data.test_ood
    n_avail = len(test_ds)
    pick_idx = np.linspace(0, n_avail - 1, num=min(count, n_avail), dtype=np.int64)

    phi_b, _, _, _, _, _ = test_ds._slice_batch_tensors(pick_idx, device)
    len_logits, dig_logits = model(phi_b)
    pred_lens = (len_logits.argmax(dim=-1).cpu().numpy() + 1).tolist()
    pred_digs = dig_logits.argmax(dim=-1).cpu().numpy()

    samples = []
    for row_i, idx in enumerate(pick_idx):
        true_n, true_p, true_len, true_digs = test_ds.get_sample_row(int(idx))
        p_len = pred_lens[row_i]
        p_digs = pred_digs[row_i]
        pred_val = decode_digits_to_int(p_digs, p_len, data.base)
        samples.append(
            {
                "n": true_n,
                "true_prime": true_p,
                "pred_prime": pred_val,
                "true_len": true_len,
                "pred_len": p_len,
                "true_digits_lsb": true_digs.tolist(),
                "pred_digits_lsb": p_digs.tolist(),
            }
        )
    return samples


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _append_experiment_history(
    run_dir: Path,
    config: ExperimentConfig,
    data: PrimeExperimentData,
    summary: dict,
) -> None:
    """Append every completed run with git commit & metrics to outputs/experiment_history.*."""
    history_root = Path(config.output_dir)
    history_root.mkdir(parents=True, exist_ok=True)
    snap = summary["final_diagnostics"]
    ood = snap["ood"]
    val = snap["val"]
    sp = snap["spectral"]
    d_max = len(ood["per_digit_acc"])
    mean_svd_ent = float(np.mean([sp[f"d_{k}"]["svd_entropy_norm"] for k in range(d_max)]))

    record = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _get_git_commit(),
        "run_dir": str(run_dir),
        "base": config.base,
        "mode": config.mode,
        "n_primes": data.n_total,
        "d_max": data.d_max,
        "split_mode": config.split_mode,
        "use_wheel_exceptions": config.use_wheel_exceptions,
        "use_recon_loss": config.use_recon_loss,
        "epochs": config.epochs,
        "best_val_mean_digit_acc": round(float(summary["best_val_mean_digit_acc"]), 6),
        "val_len_acc": round(float(val["length_acc"]), 6),
        "ood_len_acc": round(float(ood["length_acc"]), 6),
        "val_mean_digit_acc": round(float(val["mean_digit_acc"]), 6),
        "ood_mean_digit_acc": round(float(ood["mean_digit_acc"]), 6),
        "ood_d0_acc": round(float(ood["per_digit_acc"][0]), 6),
        "ood_consec_dup_rate": round(float(ood["consec_dup_rate"]), 6),
        "d0_svd_entropy_norm": round(float(sp["d_0"]["svd_entropy_norm"]), 6),
        "mean_digit_svd_entropy_norm": round(mean_svd_ent, 6),
        "ood_wheel_slot_acc": ood.get("wheel_slot_acc"),
        "ood_exc_jump_acc": ood.get("exc_jump_acc"),
    }

    jsonl_path = history_root / "experiment_history.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    csv_path = history_root / "experiment_history.csv"
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(record.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(record)


def save_checkpoint(
    path: Path,
    model: BlindPrimeEigenNet,
    config: ExperimentConfig,
    data: PrimeExperimentData,
    epoch: int,
    val_mean_digit_acc: float,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> None:
    payload = {
        "epoch": epoch,
        "val_mean_digit_acc": val_mean_digit_acc,
        "model_state_dict": model.state_dict(),
        "config": config.to_dict(),
        "d_max": data.d_max,
        "pnt_mean": data.encoder.pnt_mean.tolist(),
        "pnt_std": data.encoder.pnt_std.tolist(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(payload, path)


def run_experiment(config: ExperimentConfig) -> dict:
    set_seed(config.seed)
    device = torch.device(config.resolve_device())
    use_amp = bool(config.amp and device.type == "cuda")
    run_dir = config.resolve_run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Building blind prime dataset (base={config.base}, n_primes={config.n_primes:,}, "
        f"streaming={config.is_streaming()})..."
    )
    t0 = time.perf_counter()
    data = build_datasets(config, target_device=device)
    prep_sec = time.perf_counter() - t0

    storage_mode = (
        "GPU-VRAM" if data.train.gpu_tensors is not None
        else ("RAM-preloaded" if config.preload_ram and data.streaming else ("memmap-stream" if data.streaming else "in-RAM-phi"))
    )
    print(
        f"Dataset ready in {prep_sec:.2f}s | Total={data.n_total:,} | D_max={data.d_max} | "
        f"Phi(n) dim={data.encoder.num_features} | Device={device} (amp={use_amp}, storage={storage_mode})"
    )
    print(
        f"Splits -> Train: {len(data.train):,} | Val: {len(data.val):,} | "
        f"OOD Test: {len(data.test_ood):,} | Boundary/Carry Boosted: {data.boundary_fraction*100:.2f}%"
    )
    print(
        "Digit change rates (d_0..d_{D-1}): "
        + ", ".join(f"d_{k}={r:.4f}" for k, r in enumerate(data.digit_change_rates))
    )
    print(
        "Position weights   (d_0..d_{D-1}): "
        + ", ".join(f"d_{k}={w:.3f}" for k, w in enumerate(data.position_weights.tolist()))
    )
    if data.unseen_ood_classes:
        unseen_str = ", ".join(f"{k}: {vals}" for k, vals in data.unseen_ood_classes.items())
        print(
            f"[WARNING] Split='{config.split_mode}' has OOD classes absent from Train -> {unseen_str}. "
            "Softmax heads cannot extrapolate to unseen discrete labels (use --split_mode interleaved to test full digit coverage)."
        )

    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                **config.to_dict(),
                "resolved_d_max": data.d_max,
                "resolved_n_total": data.n_total,
                "resolved_streaming": data.streaming,
                "phi_dim": data.encoder.num_features,
                "device": str(device),
            },
            f,
            indent=2,
        )

    model = BlindPrimeEigenNet(
        in_features=data.encoder.num_features,
        base=data.base,
        d_max=data.d_max,
        mode=config.mode,
        probe_hidden_dim=config.probe_hidden_dim,
        hidden_dim=config.hidden_dim,
        num_res_blocks=config.num_res_blocks,
        head_hidden_dim=config.head_hidden_dim,
        dropout=config.dropout,
        use_wheel_exceptions=config.use_wheel_exceptions,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: BlindPrimeEigenNet(mode={config.mode}) | Parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=config.lr * 0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    position_weights = data.position_weights.to(device)
    digit_values = torch.arange(data.base, dtype=torch.float32, device=device)
    base_powers_f64 = torch.tensor(
        [float(data.base**k) for k in range(data.d_max)], dtype=torch.float64, device=device
    )

    tracker = SpectralDiagnosticsTracker(
        model=model,
        encoder=data.encoder,
        run_dir=run_dir,
        val_probe_features=data.val.get_probe_features(512, device),
    )

    best_val_acc = -1.0
    start_epoch = 1
    if config.resume:
        ckpt_path = Path(config.resume)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_acc = float(ckpt.get("val_mean_digit_acc", -1.0))
        print(f"Resumed from {ckpt_path} (completed epoch {ckpt['epoch']}, starting at epoch {start_epoch})")

    last_snapshot = None
    total_train_batches = data.train.num_batches(config.batch_size)

    for epoch in range(start_epoch, config.epochs + 1):
        model.train()
        running_loss = 0.0
        running_batches = 0

        batch_iter = data.train.iter_batches(
            batch_size=config.batch_size,
            shuffle=True,
            device=device,
        )
        pbar = tqdm(
            batch_iter,
            total=total_train_batches,
            desc=f"Epoch {epoch}/{config.epochs}",
            leave=False,
        )
        for phi_b, digits_b, len_b, sw_b, lnp_b, wheel_b in pbar:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                len_logits, dig_logits, aux_logits = model.forward_with_aux(phi_b)
                loss, ce_val, recon_val = compute_blind_loss(
                    length_logits=len_logits,
                    digit_logits=dig_logits,
                    target_digits=digits_b,
                    target_lengths=len_b,
                    sample_weights=sw_b,
                    ln_primes=lnp_b,
                    position_weights=position_weights,
                    base=data.base,
                    use_recon_loss=config.use_recon_loss,
                    recon_loss_weight=config.recon_loss_weight,
                    digit_values=digit_values,
                    base_powers_f64=base_powers_f64,
                    aux_logits=aux_logits,
                    wheel_targets=wheel_b,
                    wheel_loss_weight=config.wheel_loss_weight,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            running_batches += 1
            if running_batches % 25 == 0 or running_batches == total_train_batches:
                pbar.set_postfix(ce=f"{ce_val:.3f}", recon=f"{recon_val:.3f}")

        scheduler.step()
        avg_train_loss = running_loss / max(running_batches, 1)

        is_diag_epoch = (epoch % config.diag_every == 0) or (epoch == config.epochs)
        if is_diag_epoch:
            eval_cap = config.max_eval_samples if (data.streaming and config.max_eval_samples > 0) else None
            train_eval_cap = min(50_000, len(data.train)) if len(data.train) > 50_000 else None
            train_metrics = evaluate_split(
                model, data.train, config.eval_batch_size, device, max_samples=train_eval_cap
            )
            val_metrics = evaluate_split(
                model, data.val, config.eval_batch_size, device, max_samples=eval_cap
            )
            ood_metrics = evaluate_split(
                model, data.test_ood, config.eval_batch_size, device, max_samples=eval_cap
            )

            last_snapshot = tracker.record(
                epoch=epoch,
                train_loss=avg_train_loss,
                model=model,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                ood_metrics=ood_metrics,
                device=device,
            )
            print_diagnostic_summary(last_snapshot, data.d_max)

            if val_metrics["mean_digit_acc"] > best_val_acc:
                best_val_acc = val_metrics["mean_digit_acc"]
                save_checkpoint(
                    run_dir / "best_model.pt",
                    model,
                    config,
                    data,
                    epoch,
                    best_val_acc,
                    optimizer=optimizer,
                    scheduler=scheduler,
                )
            save_checkpoint(
                run_dir / "last_model.pt",
                model,
                config,
                data,
                epoch,
                best_val_acc,
                optimizer=optimizer,
                scheduler=scheduler,
            )

    save_checkpoint(
        run_dir / "last_model.pt",
        model,
        config,
        data,
        config.epochs,
        best_val_acc,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    samples = sample_ood_predictions(model, data, device, count=8)
    summary = {
        "final_epoch": config.epochs,
        "best_val_mean_digit_acc": best_val_acc,
        "final_diagnostics": last_snapshot,
        "ood_sample_predictions": samples,
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _append_experiment_history(run_dir, config, data, summary)

    print(f"\nRun complete! Artifacts saved to: {run_dir}")
    print("Sample OOD Predictions (Blind n -> Predicted Digits vs True Prime):")
    for s in samples:
        print(
            f"  n={s['n']:,} | true={s['true_prime']:,} (len={s['true_len']}) | "
            f"pred={s['pred_prime']:,} (len={s['pred_len']}) | "
            f"d_lsb_true={s['true_digits_lsb']} vs d_lsb_pred={s['pred_digits_lsb']}"
        )

    return summary


if __name__ == "__main__":
    cfg = parse_args()
    run_experiment(cfg)
