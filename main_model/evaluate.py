# score a main model checkpoint with 1..4 views, same outputs as baseline/evaluate.py
#   python3 evaluate.py --ckpt runs/main_run/best.pt --split val --isaac_root ~/cs230-data
# only use --split test at the very end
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
from data import build_split, collate
from model import build_model
from train import get_device

SUBSETS = ["all", "no_twins", "label_ok", "ok_no_twins"]


def predict(model, ds, k, device, batch_size=8):
    # per dish: predicted and true nutrients, plus ingredient error counts
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    rows = {key: [] for key in ["preds", "labels", "twin", "ok", "tp", "fp", "fn",
                                "mass_err", "n_present", "dish_mass_err"]}
    with torch.no_grad():
        for batch in loader:
            out = model(batch["images"][:, :k].to(device), batch["mask"][:, :k].to(device))
            out = {key: val.cpu() for key, val in out.items()}
            present = batch["present"][:, model.ingr_idx.cpu()] > 0
            grams = batch["grams"][:, model.ingr_idx.cpu()]
            pred_present = torch.sigmoid(out["presence_logits"]) > 0.5

            rows["preds"].append(out["totals"])
            rows["labels"].append(batch["labels"])
            rows["twin"].append(batch["twin_in_train"].bool())
            rows["ok"].append(batch["label_ok"].bool())
            rows["tp"].append((pred_present & present).sum(1))
            rows["fp"].append((pred_present & ~present).sum(1))
            rows["fn"].append((~pred_present & present).sum(1))
            rows["mass_err"].append(((out["mass"] - grams).abs() * present).sum(1))
            rows["n_present"].append(present.sum(1))
            rows["dish_mass_err"].append((out["expected_mass"].sum(1) - grams.sum(1)).abs())
    return {key: torch.cat(val) for key, val in rows.items()}


def subset_masks(r):
    twin, ok = r["twin"], r["ok"]
    return {"all": torch.ones_like(twin), "no_twins": ~twin, "label_ok": ok,
            "ok_no_twins": ok & ~twin}


def metrics_for(r, keep):
    p, l = r["preds"][keep], r["labels"][keep]
    mae = (p - l).abs().mean(dim=0)
    row = {"n_dishes": int(keep.sum())}
    for i, name in enumerate(TARGET_NAMES):
        row[name + "_mae"] = mae[i].item()
    row["calories_mae_pct_of_mean"] = 100.0 * mae[0].item() / l[:, 0].mean().item()
    tp, fp, fn = (r[key][keep].sum().item() for key in ["tp", "fp", "fn"])
    row["presence_f1"] = 2 * tp / max(2 * tp + fp + fn, 1)
    row["ingr_mass_mae"] = r["mass_err"][keep].sum().item() / max(r["n_present"][keep].sum().item(), 1)
    row["dish_mass_mae"] = r["dish_mass_err"][keep].mean().item()
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--isaac_root", default=None)
    parser.add_argument("--isaac_repo", default=None)
    parser.add_argument("--max_views", type=int, default=None)  # default is num_views from the run
    args = parser.parse_args()

    device = get_device()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**ckpt["config"])
    for key in ["isaac_root", "isaac_repo"]:
        if getattr(args, key) is not None:
            setattr(cfg, key, getattr(args, key))
    max_views = args.max_views or cfg.num_views
    model = build_model(cfg, state_dict=ckpt["model"]).to(device)

    out_dir = os.path.join(os.path.dirname(args.ckpt), "eval_" + args.split)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for k in range(1, max_views + 1):
        r = predict(model, build_split(cfg, args.split, k), k, device)
        print("k", k, "dishes", len(r["preds"]), "twins", int(r["twin"].sum()),
              "not ok", int((~r["ok"]).sum()))
        for name, keep in subset_masks(r).items():
            if keep.sum() == 0:
                continue
            row = {"num_views": k, "subset": name, **metrics_for(r, keep)}
            rows.append(row)
            if name == "all":
                print(f"views {k}  cal mae {row['calories_mae']:.2f} "
                      f"({row['calories_mae_pct_of_mean']:.1f}% of mean)  "
                      f"f1 {row['presence_f1']:.3f}  ingr g mae {row['ingr_mass_mae']:.1f}")
        last = r

    with open(os.path.join(out_dir, "mae_vs_views.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    final = {r["subset"]: r for r in rows if r["num_views"] == max_views}
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"ckpt": args.ckpt, "split": args.split, "views": max_views,
                   "subsets": final}, f, indent=2)
    for name, r in final.items():
        print(name, "n", r["n_dishes"], "cal mae", round(r["calories_mae"], 2))

    # calorie error vs number of views
    plt.figure(figsize=(5.5, 4))
    for name in SUBSETS:
        pts = [(r["num_views"], r["calories_mae"]) for r in rows if r["subset"] == name]
        if pts:
            plt.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=name)
    plt.xlabel("number of views at test time")
    plt.ylabel("calorie MAE (kcal)")
    plt.xticks(list(range(1, max_views + 1)))
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "mae_vs_views.png"), dpi=150)
    plt.close()

    # predicted vs true, with the most views
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for i, name in enumerate(TARGET_NAMES):
        ax = axes[i]
        ax.scatter(last["labels"][:, i], last["preds"][:, i], s=10)
        lim = max(last["labels"][:, i].max().item(), last["preds"][:, i].max().item())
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
