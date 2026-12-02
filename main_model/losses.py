# loss and val metrics for the main model
import torch
import torch.nn.functional as F

from config import TARGET_NAMES


def main_loss(out, batch_present, batch_grams, labels, std, cfg, model):
    """L = bce(presence) + lambda_mass * gram L1 + lambda_nutr * nutrient L1
           + lambda_absent * absent grams + lambda_corr * correction size (hybrid only)

    batch_present, batch_grams: (B, 555) from the batch. labels: (B, 4) true totals.
    std: (4,) train std of the targets.
    - bce: is each ingredient in the dish. pos_weight boosts the rare 1s
    - mass: grams error, only on ingredients that are really there, divided by mass_scale
    - nutr: dish nutrient error divided by the train std, same scaling as the baseline loss,
      so calories (~200 kcal) dont drown out the gram targets
    - absent: expected grams p_k * r_k summed over ingredients NOT in the dish, divided by
      mass_scale. r_k is detached so only presence is pushed down, not the gram estimates.
      without it, ~200 absent ingredients with small p each add up to most of the calories
    - corr: size of the hybrid correction divided by the train std (0 if not hybrid)
    returns the total loss and a dict of the parts
    """
    present = batch_present[:, model.ingr_idx]
    grams = batch_grams[:, model.ingr_idx]

    pos_weight = torch.tensor(cfg.pos_weight, device=present.device)
    bce = F.binary_cross_entropy_with_logits(out["presence_logits"], present, pos_weight=pos_weight)

    is_present = present > 0
    mass = ((out["mass"] - grams).abs() * is_present).sum() / is_present.sum().clamp(min=1)
    mass = mass / model.mass_scale

    nutr = ((out["totals"] - labels).abs() / std).mean()

    p = torch.sigmoid(out["presence_logits"])
    absent = (p * out["mass"].detach() * ~is_present).sum(dim=1).mean() / model.mass_scale

    corr = (out["correction"].abs() / std).mean()

    total = (bce + cfg.lambda_mass * mass + cfg.lambda_nutr * nutr
             + cfg.lambda_absent * absent + cfg.lambda_corr * corr)
    return total, {"bce": bce.item(), "mass": mass.item(), "nutr": nutr.item(),
                   "absent": absent.item(), "corr": corr.item()}


class ValMetrics:
    """adds up errors over the val set, then .compute() gives the averages

    val_loss: L1 on standardized nutrients, same definition as the baseline val_loss
    <target>_mae: nutrient MAE in kcal or grams, same as the baseline
    presence_f1: ingredient detection F1, with present = p > 0.5
    ingr_mass_mae: grams error on ingredients that are really there (r_k vs true grams)
    dish_mass_mae: error of the dish's total grams (sum of p_k * r_k vs true total)
    phantom_kcal: predicted calories per dish that come from ingredients NOT in the dish
    lookup_val_loss: val_loss of the ingredient lookup alone (= val_loss unless hybrid)
    corr_kcal: average size of the hybrid correction on calories, per dish
    """

    def __init__(self):
        self.n = 0
        self.loss_sum = 0.0
        self.abs_err = torch.zeros(4)
        self.tp = self.fp = self.fn = 0
        self.mass_err = 0.0
        self.n_present = 0
        self.dish_mass_err = 0.0
        self.phantom_kcal = 0.0
        self.lookup_loss_sum = 0.0
        self.corr_kcal = 0.0

    def update(self, out, labels, std, batch_present, batch_grams, model):
        preds = out["totals"]
        self.n += preds.shape[0]
        self.loss_sum += ((preds - labels).abs() / std).mean(dim=1).sum().item()
        self.abs_err += (preds - labels).abs().sum(dim=0).cpu()
        self.lookup_loss_sum += ((out["lookup"] - labels).abs() / std).mean(dim=1).sum().item()
        self.corr_kcal += out["correction"][:, 0].abs().sum().item()

        present = batch_present[:, model.ingr_idx] > 0
        grams = batch_grams[:, model.ingr_idx]
        pred_present = torch.sigmoid(out["presence_logits"]) > 0.5
        self.tp += (pred_present & present).sum().item()
        self.fp += (pred_present & ~present).sum().item()
        self.fn += (~pred_present & present).sum().item()
        self.mass_err += ((out["mass"] - grams).abs() * present).sum().item()
        self.n_present += present.sum().item()
        self.dish_mass_err += (out["expected_mass"].sum(1) - grams.sum(1)).abs().sum().item()
        calories_per_gram = model.per_gram[:, 0]
        self.phantom_kcal += ((out["expected_mass"] * ~present) @ calories_per_gram).sum().item()

    def compute(self):
        mae = self.abs_err / self.n
        result = {"val_loss": self.loss_sum / self.n}
        for i, name in enumerate(TARGET_NAMES):
            result[name + "_mae"] = mae[i].item()
        result["presence_f1"] = 2 * self.tp / max(2 * self.tp + self.fp + self.fn, 1)
        result["ingr_mass_mae"] = self.mass_err / max(self.n_present, 1)
        result["dish_mass_mae"] = self.dish_mass_err / self.n
        result["phantom_kcal"] = self.phantom_kcal / self.n
        result["lookup_val_loss"] = self.lookup_loss_sum / self.n
        result["corr_kcal"] = self.corr_kcal / self.n
        return result
