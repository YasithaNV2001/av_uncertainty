"""Train (or load) models, evaluate three uncertainty-estimation methods on
GTSRB, run the OOD (SVHN) and aleatoric (corruption) experiments, and save
all results/figures. Entry point: `python experiments.py`."""

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import data
import metrics
import uncertainty
from model import DEVICE, build_model

CHECKPOINT_DIR = "checkpoints"
FIGURES_DIR = "figures"
RESULTS_PATH = "results.json"


def parse_args():
    p = argparse.ArgumentParser(description="Uncertainty estimation for GTSRB traffic-sign classification")
    p.add_argument("--ensemble", type=int, default=5, help="Number of ensemble members M")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--mc-samples", type=int, default=30, help="T, number of MC Dropout forward passes")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=data.SEED)
    p.add_argument("--force-retrain", action="store_true")
    p.add_argument("--target-accuracy", type=float, default=0.95)
    p.add_argument("--num-workers", type=int, default=4,
                   help="DataLoader worker processes (I/O-bound image decode/resize is the CPU bottleneck)")
    p.add_argument("--corruption-samples", type=int, default=1500,
                   help="Test-set subsample size for the aleatoric/corruption sweep "
                        "(15 severity x corruption-type combinations, each re-run through T MC-Dropout "
                        "passes -- kept smaller than the full test set so the default run stays under ~1h on CPU)")
    return p.parse_args()


def make_loader(dataset, batch_size, shuffle, num_workers):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, persistent_workers=(num_workers > 0),
    )


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def train_one_model(model, train_loader, val_loader, epochs, lr):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    best_val_acc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, n_seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
            n_seen += x.size(0)

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        val_acc = correct / total
        print(f"    epoch {epoch:2d}/{epochs}  train_loss={running_loss / n_seen:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_acc


def get_or_train_model(member_idx, train_set, val_set, args):
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"model_{member_idx}.pt")
    seed = args.seed + member_idx
    model = build_model(num_classes=data.NUM_CLASSES, seed=seed)

    if os.path.exists(ckpt_path) and not args.force_retrain:
        print(f"[member {member_idx}] loading checkpoint {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        return model

    print(f"[member {member_idx}] training (seed={seed})")
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, generator=g,
        num_workers=args.num_workers, persistent_workers=(args.num_workers > 0),
    )
    val_loader = make_loader(val_set, 256, False, args.num_workers)
    model, best_val_acc = train_one_model(model, train_loader, val_loader, args.epochs, args.lr)
    print(f"[member {member_idx}] best val_acc={best_val_acc:.4f}")
    torch.save(model.state_dict(), ckpt_path)
    return model


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def fig_dataset_samples(path, seed):
    raw_test = data.get_gtsrb_test_raw()
    svhn_raw = data.get_svhn_raw()
    rng = np.random.RandomState(seed)
    id_idx = rng.choice(len(raw_test), 5, replace=False)
    ood_idx = rng.choice(len(svhn_raw), 5, replace=False)

    fig, axes = plt.subplots(3, 5, figsize=(10, 6.5))
    for col, idx in enumerate(id_idx):
        img, label = raw_test[int(idx)]
        axes[0, col].imshow(img.permute(1, 2, 0).numpy())
        axes[0, col].set_title(f"ID: class {label}", fontsize=8)
        axes[0, col].axis("off")
    for col, idx in enumerate(ood_idx):
        img, _ = svhn_raw[int(idx)]
        axes[1, col].imshow(img.permute(1, 2, 0).numpy())
        axes[1, col].set_title("OOD (SVHN)", fontsize=8)
        axes[1, col].axis("off")

    base_img, _ = raw_test[int(id_idx[0])]
    corruption_labels = ["clean"] + list(data.CORRUPTION_TYPES)
    for col, ct in enumerate(corruption_labels):
        if ct == "clean":
            img = base_img
        else:
            g = torch.Generator().manual_seed(seed)
            img = data.apply_corruption(base_img, ct, severity=3, generator=g)
        axes[2, col].imshow(img.permute(1, 2, 0).numpy())
        axes[2, col].set_title(ct, fontsize=8)
        axes[2, col].axis("off")
    axes[2, 4].axis("off")

    fig.suptitle("Dataset samples: ID (GTSRB), OOD (SVHN), corruptions (severity 3)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_reliability(reliability, summary, path):
    methods = list(reliability.keys())
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4.5), sharey=True)
    if len(methods) == 1:
        axes = [axes]
    for ax, name in zip(axes, methods):
        bins = reliability[name]
        centers = [(b["bin_lo"] + b["bin_hi"]) / 2 for b in bins]
        accs = [b["accuracy"] for b in bins]
        width = (1.0 / len(bins)) * 0.9
        ax.bar(centers, accs, width=width, edgecolor="black", alpha=0.8, label="accuracy")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect calibration")
        ax.set_title(f"{name}\nECE={summary[name]['ece']:.4f}")
        ax.set_xlabel("confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_rejection_curves(rejection_curves, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, curve in rejection_curves.items():
        fracs = [c["rejection_fraction"] for c in curve]
        accs = [c["retained_accuracy"] for c in curve]
        ax.plot(fracs, accs, marker="o", label=name)
    ax.set_xlabel("rejection fraction")
    ax.set_ylabel("retained accuracy")
    ax.set_title("Accuracy-rejection curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_ood_histograms(raw_hists, path):
    methods = list(raw_hists.keys())
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4))
    if len(methods) == 1:
        axes = [axes]
    for ax, name in zip(axes, methods):
        id_u, ood_u = raw_hists[name]
        ax.hist(id_u, bins=30, alpha=0.6, label="ID (GTSRB test)", density=True)
        ax.hist(ood_u, bins=30, alpha=0.6, label="OOD (SVHN)", density=True)
        ax.set_title(name)
        ax.set_xlabel("uncertainty (entropy)")
    axes[0].set_ylabel("density")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_grouped_bar(summary, path):
    methods = list(summary.keys())
    metric_names = ["accuracy", "ece", "ood_auroc"]
    x = np.arange(len(methods))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, mname in enumerate(metric_names):
        vals = [summary[m][mname] for m in methods]
        ax.bar(x + (i - 1) * width, vals, width=width, label=mname)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 1.05)
    ax.set_title("Accuracy / ECE / OOD-AUROC across methods")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_corruption(corruption_results, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ct, entries in corruption_results.items():
        sevs = [e["severity"] for e in entries]
        accs = [e["accuracy"] for e in entries]
        uncs = [e["mean_aleatoric"] for e in entries]
        axes[0].plot(sevs, accs, marker="o", label=ct)
        axes[1].plot(sevs, uncs, marker="o", label=ct)
    axes[0].set_xlabel("corruption severity")
    axes[0].set_ylabel("accuracy")
    axes[0].set_title("Accuracy vs corruption severity")
    axes[0].legend()
    axes[1].set_xlabel("corruption severity")
    axes[1].set_ylabel("mean aleatoric uncertainty (MC Dropout)")
    axes[1].set_title("Uncertainty vs corruption severity")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Misc helpers
# --------------------------------------------------------------------------

def histogram_bins(id_u, ood_u, n_bins=30):
    id_u = np.asarray(id_u)
    ood_u = np.asarray(ood_u)
    lo = float(min(id_u.min(), ood_u.min()))
    hi = float(max(id_u.max(), ood_u.max()))
    if hi <= lo:
        hi = lo + 1e-6
    edges = np.linspace(lo, hi, n_bins + 1)
    id_counts, _ = np.histogram(id_u, bins=edges)
    ood_counts, _ = np.histogram(ood_u, bins=edges)
    return {"bin_edges": edges.tolist(), "id_counts": id_counts.tolist(), "ood_counts": ood_counts.tolist()}


def print_summary_table(summary):
    headers = ["method", "accuracy", "ece", "ood_auroc", "ood_aupr", "coverage@target"]
    rows = []
    for name, s in summary.items():
        rows.append([
            name,
            f"{s['accuracy']:.4f}",
            f"{s['ece']:.4f}",
            f"{s['ood_auroc']:.4f}",
            f"{s['ood_aupr']:.4f}",
            f"{s['test_coverage_with_val_threshold']:.4f}",
        ])
    col_widths = [max(len(r[i]) for r in ([headers] + rows)) for i in range(len(headers))]

    def fmt_row(row):
        return " | ".join(cell.ljust(col_widths[i]) for i, cell in enumerate(row))

    print("\n=== Summary ===")
    print(fmt_row(headers))
    print("-+-".join("-" * w for w in col_widths))
    for row in rows:
        print(fmt_row(row))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    args = parse_args()
    data.set_seed(args.seed)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    t_start = time.time()
    print(f"Device: {DEVICE}")
    print("Loading GTSRB / SVHN ...")
    train_set, val_set, test_set = data.get_gtsrb_datasets(seed=args.seed)
    svhn_set = data.get_svhn_ood()
    print(f"  train={len(train_set)}  val={len(val_set)}  test={len(test_set)}  svhn_ood={len(svhn_set)}")

    val_loader = make_loader(val_set, 256, False, args.num_workers)
    test_loader = make_loader(test_set, 256, False, args.num_workers)
    svhn_loader = make_loader(svhn_set, 256, False, args.num_workers)

    print(f"\nTraining/loading ensemble of {args.ensemble} models (epochs={args.epochs}) ...")
    models = [get_or_train_model(i, train_set, val_set, args) for i in range(args.ensemble)]
    model0 = models[0]

    print("\nEvaluating on clean GTSRB test / validation / SVHN-OOD sets ...")
    method_results, val_results, ood_results = {}, {}, {}
    for name, fn in [
        ("softmax_baseline", lambda loader: uncertainty.softmax_baseline(model0, loader)),
        ("mc_dropout", lambda loader: uncertainty.mc_dropout(model0, loader, T=args.mc_samples)),
        ("deep_ensemble", lambda loader: uncertainty.deep_ensemble(models, loader)),
    ]:
        print(f"  [{name}] test set ...")
        method_results[name] = fn(test_loader)
        print(f"  [{name}] validation set ...")
        val_results[name] = fn(val_loader)
        print(f"  [{name}] SVHN OOD set ...")
        ood_results[name] = fn(svhn_loader)

    summary, reliability, rejection_curves, ood_metrics = {}, {}, {}, {}
    histograms, raw_hists = {}, {}

    for name, res in method_results.items():
        acc = metrics.accuracy(res["preds"], res["labels"])
        ece, bins = metrics.expected_calibration_error(res["probs"], res["labels"])
        curve = metrics.accuracy_rejection_curve(res["preds"], res["labels"], res["uncertainty"])

        threshold, val_coverage = metrics.threshold_at_accuracy(
            val_results[name]["preds"], val_results[name]["labels"], val_results[name]["uncertainty"],
            target_accuracy=args.target_accuracy)
        test_coverage, test_retained_acc = metrics.apply_threshold(
            res["preds"], res["labels"], res["uncertainty"], threshold)
        direct_test_coverage = metrics.coverage_at_accuracy(
            res["preds"], res["labels"], res["uncertainty"], target_accuracy=args.target_accuracy)

        om = metrics.ood_detection_metrics(res["uncertainty"], ood_results[name]["uncertainty"])

        summary[name] = {
            "accuracy": acc,
            "ece": ece,
            "mean_uncertainty": float(res["uncertainty"].mean()),
            "mean_epistemic": float(res["epistemic"].mean()),
            "mean_aleatoric": float(res["aleatoric"].mean()),
            "val_tuned_threshold": threshold,
            "val_coverage_at_target": val_coverage,
            "test_coverage_with_val_threshold": test_coverage,
            "test_retained_accuracy_with_val_threshold": test_retained_acc,
            "test_coverage_at_target_direct": direct_test_coverage,
            "ood_auroc": om["auroc"],
            "ood_aupr": om["aupr"],
        }
        reliability[name] = bins
        rejection_curves[name] = curve
        ood_metrics[name] = om
        raw_hists[name] = (res["uncertainty"].numpy(), ood_results[name]["uncertainty"].numpy())
        histograms[name] = histogram_bins(*raw_hists[name])

    print("\nRunning aleatoric (corruption) experiment ...")
    raw_test = data.get_gtsrb_test_raw()
    n_corruption = min(args.corruption_samples, len(raw_test))
    rng = np.random.RandomState(args.seed)
    corruption_indices = rng.choice(len(raw_test), n_corruption, replace=False)
    raw_test_subset = torch.utils.data.Subset(raw_test, corruption_indices)
    print(f"  using a fixed {n_corruption}-image subset of the {len(raw_test)}-image test set "
          f"(x {len(data.CORRUPTION_TYPES)} corruption types x {len(data.SEVERITIES)} severities "
          f"x T={args.mc_samples} MC-Dropout passes -- kept under the full test set to bound runtime)")
    corruption_results = {}
    for ct in data.CORRUPTION_TYPES:
        entries = []
        for sev in data.SEVERITIES:
            corrupted = data.CorruptedDataset(raw_test_subset, ct, sev, seed=args.seed)
            # num_workers=0 here: this loop creates 15 short-lived loaders, and
            # worker-process spawn cost would dominate the (small) per-combo workload.
            loader = make_loader(corrupted, 256, False, num_workers=0)
            res = uncertainty.mc_dropout(model0, loader, T=args.mc_samples)
            acc = metrics.accuracy(res["preds"], res["labels"])
            entry = {
                "severity": sev,
                "accuracy": acc,
                "mean_uncertainty": float(res["uncertainty"].mean()),
                "mean_epistemic": float(res["epistemic"].mean()),
                "mean_aleatoric": float(res["aleatoric"].mean()),
            }
            entries.append(entry)
            print(f"    {ct:>15s} sev={sev}: acc={acc:.4f}  mean_unc={entry['mean_uncertainty']:.4f}")
        corruption_results[ct] = entries

    print("\nGenerating figures ...")
    fig_dataset_samples(os.path.join(FIGURES_DIR, "01_dataset_samples.png"), seed=args.seed)
    fig_reliability(reliability, summary, os.path.join(FIGURES_DIR, "02_reliability_diagrams.png"))
    fig_rejection_curves(rejection_curves, os.path.join(FIGURES_DIR, "03_accuracy_rejection_curves.png"))
    fig_ood_histograms(raw_hists, os.path.join(FIGURES_DIR, "04_ood_histograms.png"))
    fig_grouped_bar(summary, os.path.join(FIGURES_DIR, "05_grouped_bar.png"))
    fig_corruption(corruption_results, os.path.join(FIGURES_DIR, "06_corruption_severity.png"))

    elapsed = time.time() - t_start
    results = {
        "config": vars(args),
        "device": str(DEVICE),
        "dataset_sizes": {
            "train": len(train_set), "val": len(val_set), "test": len(test_set), "svhn_ood": len(svhn_set),
        },
        "elapsed_seconds": elapsed,
        "summary": summary,
        "reliability_diagrams": reliability,
        "accuracy_rejection_curves": rejection_curves,
        "ood_detection": ood_metrics,
        "uncertainty_histograms": histograms,
        "aleatoric_experiment": corruption_results,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {RESULTS_PATH}")
    print(f"Total elapsed time: {elapsed / 60:.1f} min")

    print_summary_table(summary)


if __name__ == "__main__":
    main()
