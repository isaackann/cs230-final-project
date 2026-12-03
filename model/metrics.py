"""Metrics for the ingredient model. All inputs are CPU tensors over a whole split.

Nutrients are reported in the baseline's order (calories, protein, carbs, fat), so
the two models share a results table. The lookup gives calories, fat, carb, protein.
"""

import torch

BASELINE_NAMES = ["calories", "protein", "carbs", "fat"]
LOOKUP_TO_BASELINE = [0, 3, 2, 1]   # lookup order calories, fat, carb, protein -> baseline order
TOTALS_TO_BASELINE = [0, 4, 3, 2]   # dataset totals calories, mass, fat, carb, protein -> baseline order


def nutrient_metrics(nutrients, totals, prefix=""):
    """nutrients (N, 4) in lookup order; totals (N, 5) dataset order."""
    pred = nutrients[:, LOOKUP_TO_BASELINE]
    true = totals[:, TOTALS_TO_BASELINE]
    err = pred - true
    row = {f"{prefix}{n}_mae": err[:, i].abs().mean().item() for i, n in enumerate(BASELINE_NAMES)}
    row[f"{prefix}calories_bias"] = err[:, 0].mean().item()
    row[f"{prefix}calories_mae_pct_of_mean"] = 100 * row[f"{prefix}calories_mae"] / true[:, 0].mean().item()
    return row


def nutrient_z_loss(nutrients, totals, totals_std):
    """Mean |error| / std over the 4 nutrients: the same quantity as the baseline's val_loss."""
    pred = nutrients[:, LOOKUP_TO_BASELINE]
    true = totals[:, TOTALS_TO_BASELINE]
    return ((pred - true).abs() / totals_std[TOTALS_TO_BASELINE]).mean().item()


def average_precision(scores, labels):
    """Mean over classes with at least one positive of the per-class average precision."""
    aps = []
    for j in range(scores.shape[1]):
        y = labels[:, j]
        if y.sum() == 0:
            continue
        order = scores[:, j].argsort(descending=True)
        hits = y[order]
        precision = hits.cumsum(0) / torch.arange(1, len(hits) + 1)
        aps.append((precision * hits).sum() / hits.sum())
    return torch.stack(aps).mean().item()


def expected_calibration_error(p, y, bins=15):
    p, y = p.flatten(), y.flatten()
    edges = torch.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if sel.any():
            ece += sel.float().mean().item() * abs(p[sel].mean().item() - y[sel].mean().item())
    return ece


def ingredient_metrics(p, m, present, grams, threshold=0.5):
    """p, m (gated grams), present, grams: (N, K) in vocabulary order."""
    pred = p >= threshold
    pos = present.bool()
    tp = (pred & pos).sum().item()
    precision = tp / max(pred.sum().item(), 1)
    recall = tp / max(pos.sum().item(), 1)
    abs_err = (m - grams).abs()
    return {
        "presence_f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "presence_precision": precision,
        "presence_recall": recall,
        "presence_map": average_precision(p, present),
        "presence_ece": expected_calibration_error(p, present),
        "mass_mae_present_g": abs_err[pos].mean().item(),           # per present ingredient
        "mass_abs_err_per_dish_g": abs_err.sum(1).mean().item(),    # all ingredients, summed per dish
        "leakage_g_per_dish": (m * (~pos)).sum(1).mean().item(),    # grams on absent ingredients
    }
