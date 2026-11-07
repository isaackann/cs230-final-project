# logging for each run, tensorboard + csv + json
# everything goes in runs/<run_name>/
import csv
import json
import os
import time
from dataclasses import asdict

from torch.utils.tensorboard import SummaryWriter
from torch.utils.tensorboard.summary import hparams as tb_hparams

from config import TARGET_NAMES

HISTORY_COLS = (
    ["epoch", "train_loss", "val_loss"]
    + [name + "_mae" for name in TARGET_NAMES]
    + ["lr", "epoch_time_s"]
)


class ExperimentLogger:
    def __init__(self, cfg):
        self.cfg = cfg
        self.run_dir = os.path.join(cfg.out_root, cfg.run_name)
        os.makedirs(self.run_dir, exist_ok=True)

        self.writer = SummaryWriter(log_dir=self.run_dir)
        self.history_path = os.path.join(self.run_dir, "history.csv")
        self.best_path = os.path.join(self.run_dir, "best.pt")
        self.last_path = os.path.join(self.run_dir, "last.pt")

        self.best_value = float("inf")
        self.best_epoch = -1
        self.start_time = time.time()
        self.epochs_run = 0

        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(asdict(cfg), f, indent=2)
        self.writer.add_text("config", "```\n" + json.dumps(asdict(cfg), indent=2) + "\n```")

        with open(self.history_path, "w", newline="") as f:
            csv.writer(f).writerow(HISTORY_COLS)

    def log_epoch(self, epoch, train_loss, val_loss, val_mae, lr, epoch_time):
        self.epochs_run = epoch

        self.writer.add_scalar("loss/train", train_loss, epoch)
        self.writer.add_scalar("loss/val", val_loss, epoch)
        for name in TARGET_NAMES:
            self.writer.add_scalar("mae/" + name, val_mae[name], epoch)
        self.writer.add_scalar("lr", lr, epoch)

        row = [epoch, train_loss, val_loss]
        for name in TARGET_NAMES:
            row.append(val_mae[name])
        row += [lr, epoch_time]
        with open(self.history_path, "a", newline="") as f:
            csv.writer(f).writerow(row)

        self.writer.flush()

    def is_best(self, value):
        # lower is better for everyting we track
        if value < self.best_value:
            return True
        return False

    def update_best(self, value, epoch):
        self.best_value = value
        self.best_epoch = epoch

    def finish(self, best_row):
        cfg = self.cfg
        summary = {
            "run_name": cfg.run_name,
            "freeze_mode": cfg.freeze_mode,
            "num_views": cfg.num_views,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "batch_size": cfg.batch_size,
            "dropout": cfg.dropout,
            "hidden_dim": cfg.hidden_dim,
            "seed": cfg.seed,
            "min_train_views": cfg.min_train_views,
            "data": cfg.data,
            "epochs_requested": cfg.epochs,
            "epochs_run": self.epochs_run,
            "best_metric": cfg.best_metric,
            "best_epoch": self.best_epoch,
            "best_checkpoint": self.best_path,
            "train_time_s": round(time.time() - self.start_time, 1),
        }
        for key, val in best_row.items():
            summary["best_" + key] = val

        summary_path = os.path.join(self.run_dir, "summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print("wrote", summary_path)

        # hparams tab in tensorboard
        hp = {
            "freeze_mode": cfg.freeze_mode,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "batch_size": cfg.batch_size,
            "dropout": cfg.dropout,
            "num_views": cfg.num_views,
        }
        metrics = {"hparam/best_val_loss": best_row["val_loss"],
                   "hparam/best_calories_mae": best_row["calories_mae"]}
        exp, ssi, sei = tb_hparams(hp, metrics)
        self.writer.file_writer.add_summary(exp)
        self.writer.file_writer.add_summary(ssi)
        self.writer.file_writer.add_summary(sei)
        for k, v in metrics.items():
            self.writer.add_scalar(k, v, 0)

        self.writer.flush()
        self.writer.close()
        return summary
