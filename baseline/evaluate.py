# score a checkpoint, python3 evaluate.py --ckpt runs/my_run/best.pt --split val
# only use test at the very end
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from config import Config, TARGET_NAMES
from data import build_eval_dataset, get_collate
from model import MultiViewResNet
from train import get_device

SUBSETS = ["all", "no_twins", "label_ok", "ok_no_twins"]


def predict(model, ds, k, collate_fn, mean, std, device, batch_size=8):
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    preds_all, labels_all, twin_all, ok_all = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            images = batch["images"][:, :k].to(device)
            mask = batch["mask"][:, :k].to(device)
            preds = model(images, mask)
            preds = preds * std + mean
            preds_all.append(preds.cpu())
            labels_all.append(batch["labels"])
            twin_all.append(batch["twin_in_train"])
            ok_all.append(batch["label_ok"])
    return (torch.cat(preds_all), torch.cat(labels_all),
            torch.cat(twin_all).bool(), torch.cat(ok_all).bool())


def subset_masks(twin, ok):
    all_dishes = torch.ones_like(twin)
    no_twins = ~twin
    label_ok = ok
    ok_no_twins = ok & ~twin
    masks = {}
    masks["all"] = all_dishes
    masks["no_twins"] = no_twins
    masks["label_ok"] = label_ok
    masks["ok_no_twins"] = ok_no_twins
    return masks


def metrics_for(preds, labels, keep):
    p = preds[keep]
    l = labels[keep]
    mae = (p - l).abs().mean(dim=0)
    row = {}
    row["n_dishes"] = int(keep.sum())
    for i, name in enumerate(TARGET_NAMES):
        row[name + "_mae"] = mae[i].item()
    mean_cal = l[:, 0].mean().item()
    row["calories_mae_pct_of_mean"] = 100.0 * mae[0].item() / mean_cal
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--data", default=None)         # override data option from the ckpt
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--isaac_root", default=None)
    parser.add_argument("--isaac_repo", default=None)
    parser.add_argument("--max_views", type=int, default=None)   # default is num_views from the run
    args = parser.parse_args()

    device = get_device()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**ckpt["config"])
    for key in ["data", "data_dir", "isaac_root", "isaac_repo"]:
        val = getattr(args, key)
        if val is not None:
            setattr(cfg, key, val)
    max_views = args.max_views or cfg.num_views

    model = MultiViewResNet(freeze_mode=cfg.freeze_mode, hidden_dim=cfg.hidden_dim,
                            dropout=cfg.dropout, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    mean = ckpt["target_mean"].to(device)
    std = ckpt["target_std"].to(device)
    collate_fn = get_collate(cfg)

    out_dir = os.path.join(os.path.dirname(args.ckpt), "eval_" + args.split)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    last = None
    for k in range(1, max_views + 1):
        ds = build_eval_dataset(cfg, args.split, k)
        preds, labels, twin, ok = predict(model, ds, k, collate_fn, mean, std, device)
        masks = subset_masks(twin, ok)
        print("k", k, "dishes", len(preds), "twins", int(twin.sum()), "not ok", int((~ok).sum()))
        for name in SUBSETS:
            if masks[name].sum() == 0:
                continue
            row = {"num_views": k, "subset": name}
            row.update(metrics_for(preds, labels, masks[name]))
            rows.append(row)
            if name == "all":
                print("views", k, "dishes", row["n_dishes"], "cal mae",
                      round(row["calories_mae"], 2),
                      "(", round(row["calories_mae_pct_of_mean"], 1), "% of mean )")
        last = (preds, labels)

    with open(os.path.join(out_dir, "mae_vs_views.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    final = {}
    for r in rows:
        if r["num_views"] == max_views:
            final[r["subset"]] = r
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"ckpt": args.ckpt, "split": args.split, "views": max_views,
                   "subsets": final}, f, indent=2)
    for name, r in final.items():
        print(name, "n", r["n_dishes"], "cal mae", round(r["calories_mae"], 2))

    plt.figure(figsize=(5.5, 4))
    for name in SUBSETS:
        pts = [(r["num_views"], r["calories_mae"]) for r in rows if r["subset"] == name]
        if len(pts) > 0:
            plt.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=name)
    plt.xlabel("number of views at test time")
    plt.ylabel("calorie MAE (kcal)")
    plt.xticks(list(range(1, max_views + 1)))
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "mae_vs_views.png"), dpi=150)
    plt.close()

    preds, labels = last
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for i, name in enumerate(TARGET_NAMES):
        ax = axes[i]
        ax.scatter(labels[:, i], preds[:, i], s=10)
        lim = max(labels[:, i].max().item(), preds[:, i].max().item())
        ax.plot([0, lim], [0, lim], "k--", linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("true")
        ax.set_ylabel("predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pred_vs_true.png"), dpi=150)
    plt.close()

    print("saved to", out_dir)


if __name__ == "__main__":
    main()
