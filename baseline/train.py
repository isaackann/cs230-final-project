# train one run, python3 train.py --run_name test1 --freeze_mode layer4
import argparse
import random
import time
from dataclasses import asdict, fields

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config, TARGET_NAMES
from data import build_datasets, get_collate
from logger import ExperimentLogger
from model import MultiViewResNet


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


def get_target_stats(train_ds):
    # the real dataset already has mean and std from label_stats.json
    if hasattr(train_ds, "target_mean"):
        return train_ds.target_mean.float(), train_ds.target_std.float()
    labels = train_ds.labels
    mean = labels.mean(dim=0)
    std = labels.std(dim=0) + 1e-6
    return mean, std


def run_val(model, loader, loss_fn, mean, std, device):
    model.eval()
    total_loss = 0.0
    total_abs_err = torch.zeros(4)
    n = 0
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["labels"].to(device)
            norm_labels = (labels - mean) / std

            preds = model(images, mask)
            loss = loss_fn(preds, norm_labels)

            bs = images.shape[0]
            total_loss += loss.item() * bs
            n += bs

            preds_orig = preds * std + mean
            abs_err = (preds_orig - labels).abs().sum(dim=0)
            total_abs_err += abs_err.cpu()

    val_loss = total_loss / n
    mae = total_abs_err / n
    mae_dict = {}
    for i, name in enumerate(TARGET_NAMES):
        mae_dict[name] = mae[i].item()
    return val_loss, mae_dict


def main(cfg):
    set_seed(cfg.seed)
    device = get_device()
    print("device", device)

    train_ds, val_ds = build_datasets(cfg)
    collate_fn = get_collate(cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, collate_fn=collate_fn)

    print("train dishes", len(train_ds), "val dishes", len(val_ds))

    mean, std = get_target_stats(train_ds)
    print("target mean", mean, "std", std)
    mean = mean.to(device)
    std = std.to(device)

    model = MultiViewResNet(freeze_mode=cfg.freeze_mode, hidden_dim=cfg.hidden_dim,
                            dropout=cfg.dropout, pretrained=cfg.pretrained).to(device)
    head_params = list(model.head.parameters())
    backbone_params = [p for p in model.encoder.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": cfg.lr}]
    if len(backbone_params) > 0:
        groups.append({"params": backbone_params, "lr": cfg.lr * cfg.backbone_lr_mult})
    optimizer = torch.optim.Adam(groups, weight_decay=cfg.weight_decay)
    scheduler = None
    if cfg.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    elif cfg.lr_schedule != "none":
        raise ValueError("unknown lr_schedule " + cfg.lr_schedule)
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("freeze mode", cfg.freeze_mode, "trainable params", num_trainable)
    loss_fn = nn.L1Loss()

    logger = ExperimentLogger(cfg)
    best_row = None

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        running = 0.0
        n = 0
        for batch in train_loader:
            images = batch["images"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["labels"].to(device)
            norm_labels = (labels - mean) / std
            if epoch == 1 and n == 0:
                print("first batch", tuple(images.shape), "views per dish", mask.sum(dim=1).tolist())

            # the real dataset already picks random frames, mine dont
            if cfg.data != "isaac":
                v = random.randint(cfg.min_train_views, images.shape[1])
                view_idx = torch.randperm(images.shape[1])[:v]
                images = images[:, view_idx]
                mask = mask[:, view_idx]

            optimizer.zero_grad()
            preds = model(images, mask)
            # print("preds", preds[:2], "labels", norm_labels[:2])
            loss = loss_fn(preds, norm_labels)
            loss.backward()
            optimizer.step()

            running += loss.item() * images.shape[0]
            n += images.shape[0]

        train_loss = running / n
        val_loss, val_mae = run_val(model, val_loader, loss_fn, mean, std, device)
        lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - t0

        logger.log_epoch(epoch, train_loss, val_loss, val_mae, lr, epoch_time)
        print("epoch", epoch, "train", round(train_loss, 4), "val", round(val_loss, 4),
              "cal mae", round(val_mae["calories"], 2), "time", round(epoch_time))
        if scheduler is not None:
            scheduler.step()   # after logging, so the logged lr is the one this epoch used

        if cfg.best_metric == "val_loss":
            score = val_loss
        else:
            score = val_mae[cfg.best_metric.replace("_mae", "")]

        ckpt = {
            "model": model.state_dict(),
            "epoch": epoch,
            "config": asdict(cfg),
            "target_mean": mean.cpu(),
            "target_std": std.cpu(),
        }
        torch.save(ckpt, logger.last_path)
        if logger.is_best(score):
            logger.update_best(score, epoch)
            torch.save(ckpt, logger.best_path)
            best_row = {"val_loss": val_loss}
            for name in TARGET_NAMES:
                best_row[name + "_mae"] = val_mae[name]
            print("  new best, saved checkpoint")

    summary = logger.finish(best_row)
    print("done. best epoch", summary["best_epoch"], "best val loss", summary["best_val_loss"])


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
    args = parser.parse_args()
    return Config(**vars(args))


if __name__ == "__main__":
    main(parse_args())
