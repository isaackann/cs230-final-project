"""Vocabulary and losses for the ingredient model.

Every term is averaged per dish first and then over the batch, so each dish
counts equally however many ingredients it has. Scales:

    L_p  asymmetric loss on presence, SUMMED over the K vocabulary ingredients (as in ASL).
         A mean over K=208 made the presence gradient ~70x smaller than the other
         terms, and p stayed at its prior in the 32-dish overfit check
    L_r  |log1p r_k - log1p g_k| averaged over ground-truth PRESENT ingredients only,
         so lowering p_k can never reduce mass error
    L_c  |n_hat_j - n_j| / sigma_j averaged over calories, fat, carb, protein
    L_w  |aux total mass - mass| / sigma_mass
    L_s  |sum_k m_k - mass| / sigma_mass   (the per-ingredient masses must add up)
    L_mp mean |p_k r_k - g_k| over PRESENT ingredients / train mean positive grams
    L_ma mean |p_k r_k - g_k| over ABSENT ingredients / train mean positive grams

The two final-mass terms are reduced separately per dish so the number of absent
classes does not dominate the loss. Their shared scale is fitted on train only.

sigma comes from the train label stats (label_stats.json), so the three dish-level
terms are in z-units. L_r is in log-grams and L_p in nats, so the lambdas weigh different units.
"""

from dataclasses import dataclass
import math

import torch

# Dataset TARGETS order is calories, mass, fat, carb, protein.
NUTRIENT_COLS = [0, 2, 3, 4]   # matches per_gram columns: calories, fat, carb, protein
MASS_COL = 1


class Vocabulary:
    """The ingredients that appear in at least one train dish (no "other" bucket:
    model/oracle.py shows collapsing the tail costs ~113 kcal on val dishes that have one)."""

    def __init__(self, train_ds):
        present = torch.stack([d["present"] for d in train_ds.dishes])
        grams = torch.stack([d["grams"] for d in train_ds.dishes])
        self.index = (present.sum(0) > 0).nonzero().flatten()
        self.per_gram = train_ds.ingredients.per_gram[self.index]
        self.names = [train_ds.ingredients.names[k] for k in self.index]
        g = grams[:, self.index]
        self.median_grams = torch.stack([g[g[:, j] > 0, j].median() for j in range(len(self.index))])
        self.counts = present[:, self.index].sum(0)
        self.prevalence = self.counts / len(train_ds)
        self.mean_present_grams = (g.sum() / present[:, self.index].sum()).item()

    def __len__(self):
        return len(self.index)

    def select(self, x):
        """(B, K_all) table-wide targets -> (B, K) vocabulary targets."""
        return x[:, self.index.to(x.device)]


def asymmetric_loss(logits, targets, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
    """Ridnik et al. 2021 ASL, per element (as in Ismail & Yuan 2022). Returns (B, K)."""
    p = torch.sigmoid(logits)
    p_neg = (p - clip).clamp(min=0) if clip else p           # probability shifting for negatives
    loss_pos = targets * (1 - p) ** gamma_pos * torch.log(p.clamp(min=eps))
    loss_neg = (1 - targets) * p_neg ** gamma_neg * torch.log((1 - p_neg).clamp(min=eps))
    return -(loss_pos + loss_neg)


@dataclass
class LossWeights:
    presence: float = 1.0
    mass: float = 1.0
    nutrients: float = 1.0
    total_mass: float = 0.5
    sum_mass: float = 0.5
    use_asl: bool = True
    gated_mass_present: float = 1.0
    gated_mass_absent: float = 1.0


def ingredient_losses(out, model, present, grams, totals, totals_std, w=LossWeights(), *, mass_scale=1.0):
    """present, grams: (B, K) vocabulary targets; totals: (B, 5) raw dish labels."""
    n_present = present.sum(1)
    if not (n_present > 0).all():
        raise ValueError("every training dish should have at least one vocabulary ingredient")

    if w.use_asl:
        l_p = asymmetric_loss(out["logits"], present).sum(1)
    else:
        l_p = torch.nn.functional.binary_cross_entropy_with_logits(
            out["logits"], present, reduction="none").sum(1)

    log_err = (torch.log1p(out["r"]) - torch.log1p(grams)).abs()
    l_r = (log_err * present).sum(1) / n_present

    if not math.isfinite(mass_scale) or mass_scale <= 0:
        raise ValueError("mass_scale must be positive")
    m, nutrients, sum_mass = model.decode(out["p"], out["r"])
    gram_err = (m - grams).abs() / mass_scale
    absent = 1 - present
    l_mp = (gram_err * present).sum(1) / n_present
    # If every ingredient is present, this term is zero rather than NaN.
    l_ma = (gram_err * absent).sum(1) / absent.sum(1).clamp_min(1)
    sd = totals_std.to(totals)
    l_c = ((nutrients - totals[:, NUTRIENT_COLS]).abs() / sd[NUTRIENT_COLS]).mean(1)
    l_w = (out["total_mass"] - totals[:, MASS_COL]).abs() / sd[MASS_COL]
    l_s = (sum_mass - totals[:, MASS_COL]).abs() / sd[MASS_COL]

    parts = {"presence": l_p.mean(), "mass": l_r.mean(), "nutrients": l_c.mean(),
             "total_mass": l_w.mean(), "sum_mass": l_s.mean(),
             "gated_mass_present": l_mp.mean(), "gated_mass_absent": l_ma.mean()}
    total = (w.presence * parts["presence"] + w.mass * parts["mass"] + w.nutrients * parts["nutrients"]
             + w.total_mass * parts["total_mass"] + w.sum_mass * parts["sum_mass"]
             + w.gated_mass_present * parts["gated_mass_present"]
             + w.gated_mass_absent * parts["gated_mass_absent"])
    return total, {k: v.item() for k, v in parts.items()}
