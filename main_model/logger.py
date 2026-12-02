# logging for each run: runs/<run_name>/ gets config.json, history.csv, summary.json,
# tensorboard events, best.pt and last.pt. same files and column names as the baseline,
# so baseline/summarize_runs.py can compare runs of both models
import csv
import json
import os
import time
from dataclasses import asdict

from torch.utils.tensorboard import SummaryWriter

from config import TARGET_NAMES

HISTORY_COLS = (
    ["epoch", "train_loss", "val_loss"]
    + [name + "_mae" for name in TARGET_NAMES]
    + ["lr", "epoch_time_s"]
    # main model only
    + ["train_bce", "train_mass", "train_nutr", "train_absent", "train_corr",
       "presence_f1", "ingr_mass_mae", "dish_mass_mae", "phantom_kcal",
       "lookup_val_loss", "corr_kcal"]
)


class RunLogger:
    def __init__(self, cfg):
        self.cfg = cfg
        self.run_dir = os.path.join(cfg.out_root, cfg.run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        self.history_path = os.path.join(self.run_dir, "history.csv")
        self.best_path = os.path.join(self.run_dir, "best.pt")
        self.last_path = os.path.join(self.run_dir, "last.pt")
        self.writer = SummaryWriter(log_dir=self.run_dir)
        self.start_time = time.time()
        self.best_score = float("inf")
        self.best_epoch = -1
        self.best_row = None
        self.epochs_run = 0

        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(asdict(cfg), f, indent=2)
        with open(self.history_path, "w", newline="") as f:
            csv.writer(f).writerow(HISTORY_COLS)

    def log_epoch(self, row):
        # row: dict with every name in HISTORY_COLS
        self.epochs_run = row["epoch"]
        for key in HISTORY_COLS[1:]:
            self.writer.add_scalar(key, row[key], row["epoch"])
        self.writer.flush()
        with open(self.history_path, "a", newline="") as f:
            csv.writer(f).writerow([row[key] for key in HISTORY_COLS])

    def check_best(self, score, row):
        # lower is better. returns true if this epoch is the new best
        if score >= self.best_score:
            return False
        self.best_score = score
        self.best_epoch = row["epoch"]
        self.best_row = row
        return True

    def finish(self):
        cfg = self.cfg
        summary = {"run_name": cfg.run_name, "model": "main"}
        for key in ["freeze_mode", "token_mode", "lr", "backbone_lr_mult", "lr_schedule",
                    "weight_decay", "batch_size", "dropout", "pos_weight", "lambda_mass",
                    "lambda_nutr", "lambda_absent", "nutr_start_epoch", "hybrid", "lambda_corr",
                    "min_ingr_count", "seed", "num_views", "min_train_views"]:
            summary[key] = getattr(cfg, key)
        summary.update({
            "epochs_requested": cfg.epochs,
            "epochs_run": self.epochs_run,
            "best_metric": cfg.best_metric,
            "best_epoch": self.best_epoch,
            "best_checkpoint": self.best_path,
            "train_time_s": round(time.time() - self.start_time, 1),
        })
        for key in ["val_loss"] + [n + "_mae" for n in TARGET_NAMES] + \
                   ["presence_f1", "ingr_mass_mae", "dish_mass_mae", "phantom_kcal",
                    "lookup_val_loss", "corr_kcal"]:
            summary["best_" + key] = self.best_row[key]

        path = os.path.join(self.run_dir, "summary.json")
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        print("wrote", path)
        self.writer.close()
        return summary
