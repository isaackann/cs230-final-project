# figure for the report: how one dish goes through the main model
#   frames (7x7 grid of tokens) -> where each ingredient query looks (attention heatmaps)
#   -> predicted grams per ingredient -> nutrients from the per gram table
#
#   # list good example dishes from val (correct top ingredients, accurate calories)
#   python3 visualize_attention.py --ckpt ~/cs230-runs/main_spatial_200ep/best.pt \
#       --isaac_root ~/cs230-data --pick 12
#   # draw the figure for chosen dishes
#   python3 visualize_attention.py --ckpt ... --isaac_root ~/cs230-data --dish_ids dish_1 dish_2
# uses the val split only
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.gridspec import GridSpec

from config import Config, TARGET_NAMES, TARGET_UNITS
from data import TOTALS_TO_OURS, build_split, collate
from model import GRID, build_model
from train import get_device

TEXT, TEXT2, GRIDC = "#191919", "#666666", "#e6e6e6"
TRUE_C, PRED_C = "#b4b4b4", "#257de0"   # true grams: neutral gray, predicted: blue


def run_dish(model, ds, i, device):
    # one dish through the model, with attention. returns numpy arrays
    batch = collate([ds[i]])
    with torch.no_grad():
        out = model(batch["images"].to(device), batch["mask"].to(device), return_attn=True)
    v = int(batch["mask"].sum())
    attn = out["attn"][0, :, : v * GRID].reshape(-1, v, 7, 7)       # (K, V, 7, 7)
    idx = model.ingr_idx.cpu()
    return {
        "images": batch["images"][0, :v],
        "dish_id": batch["dish_ids"][0],
        "label_ok": bool(batch["label_ok"][0]),
        "p": torch.sigmoid(out["presence_logits"][0]).cpu().numpy(),
        "grams_pred": out["expected_mass"][0].cpu().numpy(),         # p * r
        "grams_true": batch["grams"][0, idx].numpy(),
        "totals_pred": out["totals"][0].cpu().numpy(),
        "totals_true": batch["labels"][0].numpy(),
        "attn": attn.cpu().numpy(),
    }


def pick_dishes(model, ds, device, n):
    # dishes that make a clear example: reliable label, 3-6 ingredients, the 3 largest
    # predictions are all really in the dish, and calories within 10%
    rows = []
    for i in range(len(ds)):
        d = run_dish(model, ds, i, device)
        n_true = int((d["grams_true"] > 0).sum())
        top3 = np.argsort(-d["grams_pred"])[:3]
        cal_err = abs(d["totals_pred"][0] - d["totals_true"][0]) / max(d["totals_true"][0], 1)
        if d["label_ok"] and 3 <= n_true <= 6 and (d["grams_true"][top3] > 0).all() and cal_err < 0.10:
            rows.append((cal_err, d["dish_id"], n_true))
    rows.sort()
    return rows[:n]


def denorm(img, mean, std):
    return (img * std[:, None, None] + mean[:, None, None]).clamp(0, 1).permute(1, 2, 0).numpy()


def draw(d, names, mean, std, path, n_ingr=3):
    v = d["images"].shape[0]
    frames = [denorm(img, mean, std) for img in d["images"]]
    top = np.argsort(-d["grams_pred"])[:n_ingr]

    # ingredients for the grams panel: the largest predicted plus every true one, up to 8
    true_k = np.nonzero(d["grams_true"] > 0)[0]
    pred_k = np.argsort(-d["grams_pred"])[:6]
    show = list(dict.fromkeys(list(pred_k) + list(true_k)))
    show = sorted(show, key=lambda k: -max(d["grams_pred"][k], d["grams_true"][k]))[:8]

    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GRIDC, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})
    fig = plt.figure(figsize=(2.05 * v + 4.9, 2.05 * (n_ingr + 1) + 0.3))
    # left: frames and heatmaps. right: its own column, so the bar labels and the table fit
    split = 2.05 * v / (2.05 * v + 4.9)
    gs = GridSpec(n_ingr + 1, v, figure=fig, left=0.07, right=split, wspace=0.05, hspace=0.1)
    gs_r = GridSpec(2, 1, figure=fig, left=split + 0.12, right=0.98,
                    height_ratios=[n_ingr, 1], hspace=0.32)

    # row 0: input frames with the 7x7 token grid
    for j, img in enumerate(frames):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(img)
        for t in range(1, 7):
            ax.axhline(t * 32 - 0.5, color="white", lw=0.5, alpha=0.6)
            ax.axvline(t * 32 - 0.5, color="white", lw=0.5, alpha=0.6)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"view {j + 1}", fontsize=8.5, color=TEXT2)
        if j == 0:
            ax.set_ylabel("input frames\n(7x7 tokens each)", fontsize=8.5, color=TEXT)

    # rows 1..n: attention of the top ingredient queries (averaged over heads), shown as a
    # spotlight on the frame: bright = the query looked here. scaled min to max per row, so
    # the 4 views of one ingredient share one scale
    for r, k in enumerate(top, start=1):
        a = torch.from_numpy(d["attn"][k]).unsqueeze(1)                       # (V, 1, 7, 7)
        a_up = F.interpolate(a, size=frames[0].shape[:2], mode="bilinear", align_corners=False)
        a_up = ((a_up - a_up.min()) / (a_up.max() - a_up.min() + 1e-12)).squeeze(1).numpy()
        for j, img in enumerate(frames):
            ax = fig.add_subplot(gs[r, j])
            ax.imshow(img * (0.1 + 0.9 * a_up[j][..., None]))
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                truth = f"true {d['grams_true'][k]:.0f} g" if d["grams_true"][k] > 0 else "not in dish"
                ax.set_ylabel(f"{names[k]}\np = {d['p'][k]:.2f}\n{d['grams_pred'][k]:.0f} g ({truth})",
                              fontsize=8.5, color=TEXT)

    # right, top: predicted vs true grams
    ax = fig.add_subplot(gs_r[0])
    y = np.arange(len(show))[::-1]
    h = 0.38
    ax.barh(y + h / 2, [d["grams_true"][k] for k in show], height=h, color=TRUE_C, label="true")
    ax.barh(y - h / 2, [d["grams_pred"][k] for k in show], height=h, color=PRED_C,
            label="predicted (p x grams)")
    ax.set_yticks(y)
    ax.set_yticklabels([names[k] for k in show], fontsize=8)
    ax.set_xlabel("grams")
    ax.grid(axis="x", color=GRIDC, lw=0.8); ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.set_title("ingredients and grams", loc="left", fontsize=9, color=TEXT)
    ax.tick_params(axis="y", length=0)

    # right, bottom: nutrients from the lookup vs the label
    ax = fig.add_subplot(gs_r[1])
    ax.axis("off")
    ax.set_title("nutrients = sum of grams x per gram table", loc="left", fontsize=9, color=TEXT)
    cells = [[name, f"{d['totals_pred'][i]:.0f} {unit}" if i == 0 else f"{d['totals_pred'][i]:.1f} {unit}",
              f"{d['totals_true'][i]:.0f} {unit}" if i == 0 else f"{d['totals_true'][i]:.1f} {unit}"]
             for i, (name, unit) in enumerate(zip(TARGET_NAMES, TARGET_UNITS))]
    table = ax.table(cellText=cells, colLabels=["", "predicted", "true"], loc="upper left",
                     cellLoc="left", colWidths=[0.32, 0.34, 0.34])
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.35)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRIDC)
        if row == 0:
            cell.set_text_props(color=TEXT2)

    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--isaac_root", default=None)
    parser.add_argument("--isaac_repo", default=None)
    parser.add_argument("--pick", type=int, default=0, help="list this many good example dishes")
    parser.add_argument("--dish_ids", nargs="*", default=[])
    parser.add_argument("--n_ingr", type=int, default=3, help="ingredients to show heatmaps for")
    parser.add_argument("--out_dir", default="results/figures")
    args = parser.parse_args()

    device = get_device()
    ckpt = torch.load(os.path.expanduser(args.ckpt), map_location="cpu", weights_only=False)
    cfg = Config(**ckpt["config"])
    assert cfg.token_mode == "spatial", "heatmaps need a spatial token model"
    for key in ["isaac_root", "isaac_repo"]:
        if getattr(args, key) is not None:
            setattr(cfg, key, os.path.expanduser(getattr(args, key)))
    model = build_model(cfg, state_dict=ckpt["model"]).to(device).eval()

    ds = build_split(cfg, "val", cfg.val_views)   # same fixed frames as val scoring
    names = [ds.ingredients.names[int(k)] for k in model.ingr_idx.cpu()]
    from dataset import IMAGENET_MEAN, IMAGENET_STD
    mean, std = torch.tensor(IMAGENET_MEAN), torch.tensor(IMAGENET_STD)

    if args.pick:
        for cal_err, dish_id, n_true in pick_dishes(model, ds, device, args.pick):
            print(f"{dish_id}  calorie error {cal_err:.1%}  ingredients {n_true}")

    os.makedirs(args.out_dir, exist_ok=True)
    index = {d["dish_id"]: i for i, d in enumerate(ds.dishes)}
    for dish_id in args.dish_ids:
        d = run_dish(model, ds, index[dish_id], device)
        draw(d, names, mean, std, os.path.join(args.out_dir, f"attention_{dish_id}.png"), args.n_ingr)


if __name__ == "__main__":
    main()
