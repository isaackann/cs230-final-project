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


def collect(runs_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*", "summary.json"))):
        with open(path) as f:
            rows.append(json.load(f))
    return pd.DataFrame(rows)


def plot_curves(runs_dir, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for path in sorted(glob.glob(os.path.join(runs_dir, "*", "history.csv"))):
        name = os.path.basename(os.path.dirname(path))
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
    ax = df.set_index("run_name")[cols].plot(kind="bar", figsize=(9, 4))
    ax.set_ylabel("MAE (kcal for calories, g for the rest)")
    plt.xticks(rotation=45, ha="right")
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
