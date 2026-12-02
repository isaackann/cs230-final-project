# train the main model
#   python3 train.py --isaac_root ~/cs230-data --run_name main_run --epochs 15 --batch_size 16
# every field in config.py is a flag
import argparse
import random
import time
from dataclasses import asdict, fields, replace

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import Config
from data import TOTALS_TO_OURS, build_datasets, collate, ingredient_stats, target_stats
from logger import RunLogger
from losses import ValMetrics, main_loss
from model import build_model


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(cfg, model):
    # three groups:
    #   resnet: lr * backbone_lr_mult
    #   everything else (attention, queries, heads): lr
    #   biases and layernorms: lr, no weight decay. decay would pull each ingredient's
    #   presence bias toward p = 0.5 and add fake grams of every absent ingredient
    backbone, decay, no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder."):
            backbone.append(p)
        elif p.ndim <= 1:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [{"params": decay, "lr": cfg.lr},
              {"params": no_decay, "lr": cfg.lr, "weight_decay": 0.0}]
    if backbone:
        groups.append({"params": backbone, "lr": cfg.lr * cfg.backbone_lr_mult})
    optimizer = torch.optim.Adam(groups, weight_decay=cfg.weight_decay)

    scheduler = None
    if cfg.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    elif cfg.lr_schedule != "none":
        raise ValueError("unknown lr_schedule " + cfg.lr_schedule)
    return optimizer, scheduler


def check_lookup(model, train_ds):
    # sanity check: true grams times the per gram table should give the dish labels
    idx = model.ingr_idx.cpu()
    grams = torch.stack([d["grams"] for d in train_ds.dishes])[:, idx]
    labels = torch.stack([d["totals"] for d in train_ds.dishes])[:, TOTALS_TO_OURS]
    err = (grams @ model.per_gram.cpu() - labels).abs().mean(dim=0)
    print("modeling", model.num_ingr, "ingredients. lookup check (true grams vs labels, MAE):",
          [round(e, 3) for e in err.tolist()])


def evaluate(model, loader, std, device):
    model.eval()
    metrics = ValMetrics()
    with torch.no_grad():
        for batch in loader:
            out = model(batch["images"].to(device), batch["mask"].to(device))
            metrics.update(out, batch["labels"].to(device), std,
                           batch["present"].to(device), batch["grams"].to(device), model)
    return metrics.compute()


def main(cfg):
    set_seed(cfg.seed)
    device = get_device()
    print("device", device)

    train_ds, val_ds = build_datasets(cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, collate_fn=collate)
    mean, std = target_stats(train_ds)
    std = std.to(device)

    stats = ingredient_stats(train_ds, cfg.min_ingr_count)
    stats["target_std"] = std.cpu()   # only used by the hybrid correction head
    model = build_model(cfg, stats=stats).to(device)
    check_lookup(model, train_ds)
    optimizer, scheduler = make_optimizer(cfg, model)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("freeze mode", cfg.freeze_mode, "token mode", cfg.token_mode, "trainable params", n_train)

    logger = RunLogger(cfg)
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]

        # two-stage training: before nutr_start_epoch only presence and grams are trained
        epoch_cfg = cfg if epoch >= cfg.nutr_start_epoch else replace(cfg, lambda_nutr=0.0)
        if epoch == cfg.nutr_start_epoch and epoch > 1:
            print("stage 2: nutrient loss on from epoch", epoch)

        # train one epoch
        model.train()
        sums = {"loss": 0.0, "bce": 0.0, "mass": 0.0, "nutr": 0.0, "absent": 0.0, "corr": 0.0}
        n = 0
        for batch in train_loader:
            images = batch["images"].to(device)
            mask = batch["mask"].to(device)
            if epoch == 1 and n == 0:
                print("first batch", tuple(images.shape), "views per dish", mask.sum(dim=1).tolist())

            out = model(images, mask)
            loss, parts = main_loss(out, batch["present"].to(device), batch["grams"].to(device),
                                    batch["labels"].to(device), std, epoch_cfg, model)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = images.shape[0]
            n += bs
            sums["loss"] += loss.item() * bs
            for key, val in parts.items():
                sums[key] += val * bs
        if scheduler is not None:
            scheduler.step()

        # validate and log
        val = evaluate(model, val_loader, std, device)
        row = {"epoch": epoch, "train_loss": sums["loss"] / n, "lr": lr,
               "epoch_time_s": time.time() - t0,
               "train_bce": sums["bce"] / n, "train_mass": sums["mass"] / n,
               "train_nutr": sums["nutr"] / n, "train_absent": sums["absent"] / n,
               "train_corr": sums["corr"] / n, **val}
        logger.log_epoch(row)
        print(f"epoch {epoch}  train {row['train_loss']:.4f} (bce {row['train_bce']:.4f} "
              f"mass {row['train_mass']:.4f} nutr {row['train_nutr']:.4f} "
              f"absent {row['train_absent']:.3f})  "
              f"val {row['val_loss']:.4f}  cal mae {row['calories_mae']:.2f}  "
              f"f1 {row['presence_f1']:.3f}  ingr g mae {row['ingr_mass_mae']:.1f}  "
              f"phantom {row['phantom_kcal']:.0f} kcal  "
              + (f"lookup only {row['lookup_val_loss']:.4f}  corr {row['corr_kcal']:.0f} kcal  "
                 if cfg.hybrid else "") +
              f"time {row['epoch_time_s']:.0f}s")

        # checkpoints
        ckpt = {"model": model.state_dict(), "epoch": epoch, "config": asdict(cfg),
                "target_mean": mean, "target_std": std.cpu()}
        torch.save(ckpt, logger.last_path)
        if logger.check_best(row[cfg.best_metric], row):
            torch.save(ckpt, logger.best_path)
            print("  new best, saved checkpoint")

    summary = logger.finish()
    print("done. best epoch", summary["best_epoch"], "val loss", round(summary["best_val_loss"], 4),
          "cal mae", round(summary["best_calories_mae"], 2))


def parse_args():
    # a flag for every field in Config
    defaults = Config()
    parser = argparse.ArgumentParser()
    for f in fields(Config):
        default = getattr(defaults, f.name)
        if f.type is bool:
            parser.add_argument("--" + f.name, type=lambda s: s.lower() in ["1", "true", "yes"],
                                default=default)
        else:
            parser.add_argument("--" + f.name, type=f.type, default=default)
    return Config(**vars(parser.parse_args()))


if __name__ == "__main__":
    main(parse_args())
