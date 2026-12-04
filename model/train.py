"""Train the ingredient model.

    .venv/bin/python model/train.py --run_name ingr_e80_normalized --root data --epochs 80
    .venv/bin/python model/train.py --run_name smoke --limit 32 --epochs 2 --pretrained false

Writes runs/<run_name>/ with config.json, history.csv, summary.json, best.pt, last.pt,
in the same format as baseline/ so baseline/summarize_runs.py can read both.
val_loss is the mean |error|/std over calories, protein, carbs and fat, the same quantity
as the baseline's val_loss, and it picks the best checkpoint. Validation uses the
manifest frames (k = val_views), so every run and model sees the same val frames.
"""

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from data import REPO, ManifestViews, Nutrition5kViews, collate, manifest_collate
from losses import LossWeights, Vocabulary, ingredient_losses
from metrics import ingredient_metrics, nutrient_metrics, nutrient_z_loss
from net import IngredientNet


@dataclass
class Config:
    run_name: str = "ingr_test"
    root: str = str(REPO / "data")
    out_root: str = str(REPO / "runs")
    freeze_mode: str = "full"
    pretrained: bool = True
    d: int = 256
    heads: int = 8
    layers: int = 2
    dropout: float = 0.1
    lr: float = 1e-4
    backbone_lr_mult: float = 0.1  # pretrained ResNet uses one-tenth the new layers' LR
    lr_schedule: str = "cosine"   # cosine: linear warmup, then cosine decay to min_lr_frac; constant: fixed LR
    warmup_epochs: float = 1.0
    min_lr_frac: float = 0.01     # final LR as a fraction of the starting LR (cosine only)
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    batch_size: int = 16
    epochs: int = 80
    mass_parameterization: str = "normalized"  # additive reproduces the original head
    seed: int = 0
    min_train_views: int = 1
    num_views: int = 4            # max train frames, as in the baseline
    val_views: int = 4
    threshold: float = 0.5        # presence threshold for the hard decode and F1
    w_presence: float = 1.0
    w_mass: float = 1.0
    w_nutrients: float = 1.0
    w_total_mass: float = 0.5
    w_sum_mass: float = 0.5
    w_gated_mass_present: float = 1.0
    w_gated_mass_absent: float = 1.0
    use_asl: bool = True
    num_workers: int = 4
    limit: int = 0                # >0: only this many train and val dishes (smoke tests)
    val_on_train: bool = False    # overfit check: validate on the (limited) train dishes, fixed 4 frames


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, vocab, device):
    """Run a split and gather predictions and targets on the CPU."""
    model.eval()
    keys = ("p", "r", "total_mass")
    out = {k: [] for k in keys}
    meta = {k: [] for k in ("totals", "present", "grams", "label_ok", "twin_in_train", "unseen")}
    ids = []
    for batch in loader:
        o = model(batch["images"].to(device), batch["mask"].to(device))
        for k in keys:
            out[k].append(o[k].float().cpu())
        meta["totals"].append(batch["totals"])
        meta["present"].append(vocab.select(batch["present"]))
        meta["grams"].append(vocab.select(batch["grams"]))
        meta["label_ok"].append(batch["label_ok"])
        meta["twin_in_train"].append(batch["twin_in_train"])
        meta["unseen"].append(batch.get("unseen", torch.zeros_like(batch["label_ok"])))
        ids += batch["dish_ids"]
    res = {k: torch.cat(v) for k, v in {**out, **meta}.items()}
    res["dish_ids"] = ids
    return res


def decode(per_gram, p, r, threshold=None):
    gate = p if threshold is None else (p >= threshold).float()
    m = gate * r
    return m, m @ per_gram


def val_metrics(res, per_gram, totals_std, threshold):
    m_soft, n_soft = decode(per_gram, res["p"], res["r"])
    m_hard, n_hard = decode(per_gram, res["p"], res["r"], threshold)
    row = {"val_loss": nutrient_z_loss(n_soft, res["totals"], totals_std),
           "val_loss_hard": nutrient_z_loss(n_hard, res["totals"], totals_std)}
    row.update(nutrient_metrics(n_soft, res["totals"]))
    row.update(nutrient_metrics(n_hard, res["totals"], prefix="hard_"))
    row.update(ingredient_metrics(res["p"], m_soft, res["present"], res["grams"], threshold))
    row["sum_mass_mae_g"] = (m_soft.sum(1) - res["totals"][:, 1]).abs().mean().item()
    row["aux_mass_mae_g"] = (res["total_mass"] - res["totals"][:, 1]).abs().mean().item()
    return row


def lr_factor(cfg, step, total_steps, warmup_steps):
    """Multiplier on each group's base LR after `step` optimizer steps."""
    if cfg.lr_schedule == "constant":
        return 1.0
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


def build_model(cfg, vocab):
    return IngredientNet(vocab.per_gram, d=cfg.d, heads=cfg.heads, layers=cfg.layers,
                         dropout=cfg.dropout, freeze_mode=cfg.freeze_mode, pretrained=cfg.pretrained,
                         mass_parameterization=cfg.mass_parameterization)


def main(cfg):
    set_seed(cfg.seed)
    device = get_device()
    run_dir = Path(cfg.out_root) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    train_ds = Nutrition5kViews(cfg.root, "train", views=(cfg.min_train_views, cfg.num_views))
    if cfg.val_on_train:
        val_ds = Nutrition5kViews(cfg.root, "train", views=cfg.val_views, augment=False)
    else:
        val_ds = ManifestViews(cfg.root, "val", k=cfg.val_views)
    vocab = Vocabulary(train_ds)
    train_set, val_set = train_ds, val_ds
    if cfg.limit:
        train_set, val_set = Subset(train_ds, range(cfg.limit)), Subset(val_ds, range(cfg.limit))
    print(f"device {device}; train {len(train_set)} dishes, val {len(val_set)}, K={len(vocab)}")

    loader_kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                     persistent_workers=cfg.num_workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, collate_fn=collate, drop_last=len(train_set) > cfg.batch_size, **loader_kw)
    val_loader = DataLoader(val_set, shuffle=False,
                            collate_fn=collate if cfg.val_on_train else manifest_collate, **loader_kw)

    model = build_model(cfg, vocab)
    model.init_presence_prior(vocab.prevalence)
    model.init_mass_prior(vocab.median_grams)
    model.to(device)
    backbone = [p for p in model.encoder.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone}
    new = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    groups = [{"params": new, "lr": cfg.lr}]
    if backbone:
        groups.append({"params": backbone, "lr": cfg.lr * cfg.backbone_lr_mult})
    optimizer = torch.optim.Adam(groups, weight_decay=cfg.weight_decay)
    assert cfg.lr_schedule in ("cosine", "constant"), f"bad lr_schedule {cfg.lr_schedule}"
    total_steps = cfg.epochs * len(train_loader)
    warmup_steps = max(1, round(cfg.warmup_epochs * len(train_loader)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(cfg, s, total_steps, warmup_steps))
    print(f"lr schedule {cfg.lr_schedule}: {total_steps} steps, {warmup_steps} warmup")
    print(f"trainable params {sum(p.numel() for p in backbone + new) / 1e6:.1f}M "
          f"(backbone {sum(p.numel() for p in backbone) / 1e6:.1f}M)")

    weights = LossWeights(presence=cfg.w_presence, mass=cfg.w_mass,
                          nutrients=cfg.w_nutrients, total_mass=cfg.w_total_mass,
                          sum_mass=cfg.w_sum_mass, use_asl=cfg.use_asl,
                          gated_mass_present=cfg.w_gated_mass_present,
                          gated_mass_absent=cfg.w_gated_mass_absent)
    mass_scale = vocab.mean_present_grams
    print(f"final ingredient-mass loss scale: {mass_scale:.3f}g (train mean per present ingredient)")
    totals_std = train_ds.totals_std.float()
    per_gram = vocab.per_gram.float()

    history_path = run_dir / "history.csv"
    history_cols = None
    best, best_row, best_epoch, start = float("inf"), None, -1, time.time()

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        sums, n = {}, 0
        for batch in train_loader:
            images, mask = batch["images"].to(device), batch["mask"].to(device)
            out = model(images, mask)
            loss, parts = ingredient_losses(
                out, model, vocab.select(batch["present"]).to(device), vocab.select(batch["grams"]).to(device),
                batch["totals"].to(device), totals_std.to(device), weights, mass_scale=mass_scale)
            optimizer.zero_grad()
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            bs = images.shape[0]
            for k, v in {"train_loss": loss.item(), **parts}.items():
                sums[k] = sums.get(k, 0.0) + v * bs
            n += bs

        res = predict(model, val_loader, vocab, device)
        row = {"epoch": epoch, **{k: v / n for k, v in sums.items()},
               **val_metrics(res, per_gram, totals_std, cfg.threshold),
               "lr": optimizer.param_groups[0]["lr"], "epoch_time_s": time.time() - t0}
        if history_cols is None:
            history_cols = list(row)
            with open(history_path, "w", newline="") as f:
                csv.writer(f).writerow(history_cols)
        with open(history_path, "a", newline="") as f:
            csv.writer(f).writerow([row[c] for c in history_cols])
        print(f"epoch {epoch} train {row['train_loss']:.3f} val {row['val_loss']:.3f} "
              f"cal {row['calories_mae']:.1f} (hard {row['hard_calories_mae']:.1f}) "
              f"F1 {row['presence_f1']:.3f} leak {row['leakage_g_per_dish']:.1f}g "
              f"time {row['epoch_time_s']:.0f}s")

        ckpt = {"model": model.state_dict(), "epoch": epoch, "config": asdict(cfg),
                "vocab_index": vocab.index, "totals_std": totals_std, "mass_scale_g": mass_scale}
        torch.save(ckpt, run_dir / "last.pt")
        if row["val_loss"] < best:
            best, best_row, best_epoch = row["val_loss"], row, epoch
            torch.save(ckpt, run_dir / "best.pt")

    summary = {"run_name": cfg.run_name, "model": "ingredient", "freeze_mode": cfg.freeze_mode,
               "num_views": cfg.num_views, "lr": cfg.lr, "weight_decay": cfg.weight_decay,
               "batch_size": cfg.batch_size, "dropout": cfg.dropout, "seed": cfg.seed,
               "min_train_views": cfg.min_train_views, "epochs_requested": cfg.epochs,
               "epochs_run": cfg.epochs, "best_metric": "val_loss", "best_epoch": best_epoch,
               "best_checkpoint": str(run_dir / "best.pt"),
               "w_gated_mass_present": cfg.w_gated_mass_present,
               "w_gated_mass_absent": cfg.w_gated_mass_absent,
               "mass_scale_g": mass_scale,
               "mass_parameterization": cfg.mass_parameterization,
               "train_time_s": round(time.time() - start, 1),
               **{f"best_{k}": v for k, v in best_row.items() if k not in ("epoch",)}}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"done. best epoch {best_epoch}, val loss {best:.4f}, "
          f"cal MAE {best_row['calories_mae']:.1f} kcal -> {run_dir}")


def parse_args():
    defaults = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Config):
        if f.type is bool:
            p.add_argument("--" + f.name, type=lambda s: s.lower() in ("1", "true", "yes"),
                           default=getattr(defaults, f.name))
        else:
            p.add_argument("--" + f.name, type=f.type, default=getattr(defaults, f.name))
    return Config(**vars(p.parse_args()))


if __name__ == "__main__":
    main(parse_args())
