"""Three uncertainty-estimation methods, all returning the same dict shape:
probs, preds, labels, uncertainty (total, predictive entropy), epistemic
(mutual information), aleatoric (expected entropy)."""

import torch
import torch.nn.functional as F

from model import DEVICE


def _entropy(probs, eps=1e-12):
    return -(probs * torch.log(probs + eps)).sum(dim=-1)


def _run_passes(forward_fns, loader):
    """forward_fns: list of callables (x -> logits), one per stochastic pass
    (a single model re-sampled T times, or M distinct ensemble members).
    Returns stacked probs [P, N, C] and labels [N]."""
    labels_cached = None
    passes = []
    for fwd in forward_fns:
        probs_p = []
        labels_p = []
        for x, y in loader:
            x = x.to(DEVICE)
            with torch.no_grad():
                logits = fwd(x)
                probs_p.append(F.softmax(logits, dim=1).cpu())
            if labels_cached is None:
                labels_p.append(y)
        passes.append(torch.cat(probs_p))
        if labels_cached is None:
            labels_cached = torch.cat(labels_p)
    stacked = torch.stack(passes, dim=0)  # [P, N, C]
    return stacked, labels_cached


def _aggregate(stacked, labels):
    P = stacked.shape[0]
    mean_probs = stacked.mean(dim=0)  # [N, C]
    preds = mean_probs.argmax(dim=1)

    total_uncertainty = _entropy(mean_probs)  # H(mean)
    flat_entropy = _entropy(stacked.reshape(-1, stacked.shape[-1])).reshape(P, -1)
    mean_entropy = flat_entropy.mean(dim=0)  # mean(H) over passes

    epistemic = total_uncertainty - mean_entropy  # mutual information
    aleatoric = mean_entropy

    return {
        "probs": mean_probs,
        "preds": preds,
        "labels": labels,
        "uncertainty": total_uncertainty,
        "epistemic": epistemic,
        "aleatoric": aleatoric,
    }


def softmax_baseline(model, loader):
    """Single forward pass, dropout off. Uncertainty = predictive entropy."""
    model.eval()
    stacked, labels = _run_passes([model], loader)
    result = _aggregate(stacked, labels)
    # A single deterministic pass has no epistemic/aleatoric decomposition;
    # all uncertainty is reported as the (total) predictive entropy.
    result["epistemic"] = torch.zeros_like(result["uncertainty"])
    result["aleatoric"] = result["uncertainty"].clone()
    return result


def mc_dropout(model, loader, T=30):
    """Dropout active, T stochastic forward passes, average softmax."""
    model.eval()
    model.enable_mc_dropout()
    forward_fns = [model for _ in range(T)]
    stacked, labels = _run_passes(forward_fns, loader)
    return _aggregate(stacked, labels)


def deep_ensemble(models, loader):
    """M independently trained models, average softmax."""
    for m in models:
        m.eval()
    stacked, labels = _run_passes(models, loader)
    return _aggregate(stacked, labels)
