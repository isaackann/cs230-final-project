# puts every runs/*/summary.json in one csv and makes plots
import argparse
import glob
import json
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import TARGET_NAMES


def short_name(name):
    # freeze_freeze_modelayer4 -> layer4
    return name.replace("freeze_freeze_mode", "")


def collect(runs_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*", "summary.json"))):
        with open(path) as f:
            rows.append(json.load(f))
    return pd.DataFrame(rows)


def plot_curves(runs_dir, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for path in sorted(glob.glob(os.path.join(runs_dir, "*", "history.csv"))):
        name = short_name(os.path.basename(os.path.dirname(path)))
        hist = pd.read_csv(path)
        axes[0].plot(hist["epoch"], hist["val_loss"], label=name)
        axes[1].plot(hist["epoch"], hist["calories_mae"], label=name)
    axes[0].set_title("val loss")
    axes[1].set_title("val calorie MAE (kcal)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "curves.png"), dpi=150)
    plt.close()


def plot_best_mae(df, out_dir):
    cols = ["best_" + n + "_mae" for n in TARGET_NAMES]
    cols = [c for c in cols if c in df.columns]
    if len(df) == 0 or len(cols) == 0:
        return

    # calories are in kcal and the rest are in grams so they get their own plots
    table = df.set_index("run_name")[cols]
    table.index = [short_name(n) for n in table.index]
    macro_cols = [c for c in cols if c != "best_calories_mae"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 2]})
    table[["best_calories_mae"]].plot(kind="bar", ax=axes[0], legend=False, color="tab:blue")
    axes[0].set_title("calories")
    axes[0].set_ylabel("best val MAE (kcal)")
    table[macro_cols].plot(kind="bar", ax=axes[1])
    axes[1].set_title("protein, carbs, fat")
    axes[1].set_ylabel("best val MAE (g)")
    axes[1].legend([c.replace("best_", "").replace("_mae", "") for c in macro_cols])
    for ax in axes:
        ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "best_mae.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", default="runs")
    args = parser.parse_args()

    df = collect(args.runs_dir)
    if len(df) == 0:
        print("no runs found in", args.runs_dir)
        raise SystemExit

    csv_path = os.path.join(args.runs_dir, "all_runs_summary.csv")
    df.to_csv(csv_path, index=False)
    print("wrote", csv_path, "with", len(df), "runs")
    print(df[["run_name", "best_epoch", "best_val_loss", "best_calories_mae"]])

    plot_curves(args.runs_dir, args.runs_dir)
    plot_best_mae(df, args.runs_dir)
    print("wrote plots to", args.runs_dir)
