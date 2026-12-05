"""Multi-base & wheel-exception benchmark runner comparing Base 6, 10, 12, 30, etc."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import ExperimentConfig
from train import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare BlindPrimeEigenNet spectral eigenstates across number bases"
    )
    parser.add_argument(
        "--bases",
        type=int,
        nargs="+",
        default=[6, 10, 12, 30],
        help="List of number bases to compare (default: 6 10 12 30)",
    )
    parser.add_argument("--n_primes", type=int, default=500_000, help="Number of primes >= 7")
    parser.add_argument(
        "--mode",
        type=str,
        default="spectral_probe",
        choices=["spectral_probe", "deep_blind"],
        help="Model architecture mode",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Epochs per base")
    parser.add_argument("--batch_size", type=int, default=8192, help="Mini-batch size")
    parser.add_argument("--eval_batch_size", type=int, default=16384, help="Eval batch size")
    parser.add_argument("--diag_every", type=int, default=5, help="Diagnostic interval")
    parser.add_argument("--lr", type=float, default=2e-3, help="Peak learning rate")
    parser.add_argument("--split_mode", type=str, default="sequential", choices=["sequential", "interleaved"])
    parser.add_argument("--primes_path", type=str, default=None)
    parser.add_argument("--preload_gpu", action="store_true")
    parser.add_argument("--preload_ram", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--use_recon_loss", action="store_true")
    parser.add_argument(
        "--compare_wheel",
        action="store_true",
        help="Run each base twice: baseline vs --use_wheel_exceptions (49,77,91...)",
    )
    parser.add_argument("--use_wheel_exceptions", action="store_true", help="Enable wheel exceptions for all runs")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wheel_modes = [False, True] if args.compare_wheel else [args.use_wheel_exceptions]

    comp_dir = Path(args.output_dir) / f"comparison_{args.mode}_n{args.n_primes}_{args.split_mode}"
    comp_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for base in args.bases:
        for use_wheel in wheel_modes:
            tag = "wheel" if use_wheel else "base"
            run_name = f"cmp_b{base}_{args.mode}_{tag}_n{args.n_primes}_{args.split_mode}"
            cfg = ExperimentConfig(
                base=base,
                n_primes=args.n_primes,
                primes_path=args.primes_path,
                preload_ram=args.preload_ram,
                preload_gpu=args.preload_gpu,
                mode=args.mode,
                batch_size=args.batch_size,
                eval_batch_size=args.eval_batch_size,
                lr=args.lr,
                epochs=args.epochs,
                diag_every=args.diag_every,
                use_recon_loss=args.use_recon_loss,
                use_wheel_exceptions=use_wheel,
                split_mode=args.split_mode,
                amp=args.amp,
                output_dir=args.output_dir,
                run_name=run_name,
                seed=args.seed,
            )
            print(f"\n==================== Base {base} ({tag}) ====================")
            summary = run_experiment(cfg)
            snap = summary["final_diagnostics"]
            ood = snap["ood"]
            val = snap["val"]
            sp = snap["spectral"]
            d_max = len(ood["per_digit_acc"])
            mean_svd_ent = float(np.mean([sp[f"d_{k}"]["svd_entropy_norm"] for k in range(d_max)]))

            rows.append(
                {
                    "base": base,
                    "wheel_exceptions": use_wheel,
                    "d_max": d_max,
                    "val_len_acc": val["length_acc"],
                    "ood_len_acc": ood["length_acc"],
                    "val_mean_digit_acc": val["mean_digit_acc"],
                    "ood_mean_digit_acc": ood["mean_digit_acc"],
                    "ood_d0_acc": ood["per_digit_acc"][0],
                    "ood_consec_dup_rate": ood["consec_dup_rate"],
                    "d0_svd_entropy_norm": sp["d_0"]["svd_entropy_norm"],
                    "mean_digit_svd_entropy_norm": mean_svd_ent,
                    "d0_mag_entropy_norm": sp["d_0"]["mag_entropy_norm"],
                    "ood_wheel_slot_acc": ood.get("wheel_slot_acc"),
                    "ood_exc_jump_acc": ood.get("exc_jump_acc"),
                }
            )

    csv_path = comp_dir / "base_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with (comp_dir / "base_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    # Print unified comparison table
    print("\n================ Multi-Base Comparison Summary ================")
    for r in rows:
        w_str = ""
        if r["wheel_exceptions"]:
            w_str = f" | spoke={r['ood_wheel_slot_acc']:.3f} excJump={r['ood_exc_jump_acc']:.3f}"
        print(
            f"Base {r['base']:>2} (wheel={str(r['wheel_exceptions']):<5}, D={r['d_max']:>2}) | "
            f"OOD Len={r['ood_len_acc']:.3f} MeanDig={r['ood_mean_digit_acc']:.4f} "
            f"d0={r['ood_d0_acc']:.4f} | d0_svdH={r['d0_svd_entropy_norm']:.3f} "
            f"mean_svdH={r['mean_digit_svd_entropy_norm']:.3f}{w_str}"
        )

    # Comparison plot
    labels = [f"B{r['base']}{'+W' if r['wheel_exceptions'] else ''}" for r in rows]
    x = np.arange(len(rows))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.bar(x - 0.18, [r["ood_mean_digit_acc"] for r in rows], 0.36, label="OOD Mean Digit Acc")
    ax1.bar(x + 0.18, [r["ood_d0_acc"] for r in rows], 0.36, label="OOD d_0 Acc")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Multi-Base OOD Accuracy")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()

    ax2.bar(x - 0.18, [r["d0_svd_entropy_norm"] for r in rows], 0.36, label="d_0 SVD Entropy")
    ax2.bar(x + 0.18, [r["mean_digit_svd_entropy_norm"] for r in rows], 0.36, label="Mean Digit SVD Entropy")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("Normalized SVD Entropy")
    ax2.set_title("Eigenstate Sharpness Across Bases (Lower = Sharper)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(comp_dir / "base_comparison.png", dpi=150)
    plt.close(fig)
    print(f"Comparison saved to: {comp_dir}")


if __name__ == "__main__":
    main()
