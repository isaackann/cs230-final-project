"""Score the ingredient model (or rescore a baseline checkpoint) on the manifest frames.

    .venv/bin/python model/evaluate.py --ckpt runs/ingr_layer4/best.pt --split val
    .venv/bin/python model/evaluate.py --ckpt runs/ingr_layer4/best.pt --split test     # final numbers only
    .venv/bin/python model/evaluate.py --baseline_ckpt baseline/runs/layer4/best.pt --split val

Protocol (fixed before any results, see the design plan):
- Frames: the first k of each dish's manifest list (model/manifests), k in --views, nested.
- Subsets: all, label_ok, no_twins (twin_in_train=0), ok_no_twins, seen_only (no ingredient unseen in train).
- Presence threshold tau for the hard decode is tuned on val (calorie MAE, k = max views),
  saved to <run>/tau.json, and reused unchanged for test.
- Correction curves (ingredient model, k = max views, soft decode m = p*r), calorie MAE after
  correcting the top-j ingredients, j = 0..5, with the ranking computed ONCE before any correction:
    presence correction  p_k <- ground truth presence, keep r_k
    mass correction      m_k <- ground-truth grams (0 when absent)
  Curves are computed for the soft decode and for the hard decode at the val-tuned tau.
  Policies: uncertainty (presence: p(1-p); mass: p(1-p) r kcal/g), contribution (mass only:
  m kcal/g, the largest predicted calorie sources), random (mean of 20 seeds), and oracle
  (the largest per-ingredient calorie error that the intervention can fix: an upper reference).
  One correction can raise a dish's error by removing a compensating error, so the curves need not fall monotonically.

Outputs go to <ckpt dir>/eval_<split>/: metrics_vs_views.csv, metrics.json, and, for the
ingredient model, corrections.csv and corrections.png.
"""

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import REPO, ManifestViews, Nutrition5kViews, manifest_collate
from losses import Vocabulary
from metrics import ingredient_metrics, nutrient_metrics
from train import Config, build_model, decode, get_device, predict

SUBSETS = ("all", "label_ok", "no_twins", "ok_no_twins", "seen_only")
MAX_CORRECTIONS = 5
RANDOM_SEEDS = 20
TAU_GRID = [round(0.05 * i, 2) for i in range(1, 20)]


def subset_masks(res):
    ok, twin, unseen = res["label_ok"].bool(), res["twin_in_train"].bool(), res["unseen"].bool()
    return {"all": torch.ones_like(ok), "label_ok": ok, "no_twins": ~twin,
            "ok_no_twins": ok & ~twin, "seen_only": ~unseen}


def pick(res, keep):
    return {k: (v[keep] if torch.is_tensor(v) else v) for k, v in res.items()}


# ----- models -----

def load_ingredient(path, root, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    # Pre-normalization checkpoints have no typical_grams buffer and used additive grams.
    cfg = Config(**{"mass_parameterization": "additive", **ckpt["config"],
                    "root": root, "pretrained": False})
    vocab = Vocabulary(Nutrition5kViews(root, "train", augment=False))
    if not torch.equal(vocab.index, ckpt["vocab_index"]):
        raise ValueError("train vocabulary differs from the checkpoint's; was the index rebuilt?")
    model = build_model(cfg, vocab)
    model.load_state_dict(ckpt["model"])
    return model.to(device), vocab


def load_baseline(path, device):
    baseline_dir = REPO / "baseline"
    sys.path.append(str(baseline_dir))  # append: baseline/data.py must not shadow model/data.py
    spec = importlib.util.spec_from_file_location("baseline_model", baseline_dir / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    c = ckpt["config"]
    model = mod.MultiViewResNet(freeze_mode=c["freeze_mode"], hidden_dim=c["hidden_dim"],
                                dropout=c["dropout"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device), ckpt["target_mean"], ckpt["target_std"]


@torch.no_grad()
def predict_baseline(model, loader, mean, std, device):
    """Baseline outputs (calories, protein, carbs, fat) -> lookup order (calories, fat, carb, protein)."""
    model.eval()
    preds, meta = [], {k: [] for k in ("totals", "label_ok", "twin_in_train", "unseen")}
    for batch in loader:
        out = model(batch["images"].to(device), batch["mask"].to(device)).cpu() * std + mean
        preds.append(out[:, [0, 3, 2, 1]])
        for k in meta:
            meta[k].append(batch[k])
    return {"nutrients": torch.cat(preds), **{k: torch.cat(v) for k, v in meta.items()}}


# ----- threshold and corrections -----

def tune_tau(res, per_gram):
    def cal_mae(t):
        _, n = decode(per_gram, res["p"], res["r"], t)
        return (n[:, 0] - res["totals"][:, 0]).abs().mean().item()
    scores = {t: cal_mae(t) for t in TAU_GRID}
    return min(scores, key=scores.get), scores


def correction_curves(res, per_gram, tau=None):
    """tau=None corrects the soft decode p*r; a tau corrects the hard decode 1[p>=tau]*r,
    which is what a user would see (no phantom mass below the threshold)."""
    p, r, y, g = res["p"], res["r"], res["present"], res["grams"]
    kcal = per_gram[:, 0]
    true_cal = res["totals"][:, 0]
    decode_name = "soft" if tau is None else "hard"
    m = p * r if tau is None else (p >= tau).float() * r
    targets = {"presence": y * r, "mass": g}
    policies = {
        "presence": {"uncertainty": p * (1 - p)},
        "mass": {"uncertainty": p * (1 - p) * r * kcal, "contribution": m * kcal},
    }
    rows = []
    for name, corrected in targets.items():
        fixable = (m - corrected).abs() * kcal
        scores = {**policies[name], "oracle": fixable}
        for policy, score in scores.items():
            rows += curve(m, corrected, score.argsort(1, descending=True), kcal, true_cal, name, policy, decode_name)
        rand = []
        for seed in range(RANDOM_SEEDS):
            gen = torch.Generator().manual_seed(seed)
            order = torch.rand(m.shape, generator=gen).argsort(1)
            rand.append([row["calories_mae"] for row in curve(m, corrected, order, kcal, true_cal, name, "random", decode_name)])
        mean = torch.tensor(rand).mean(0)
        rows += [{"decode": decode_name, "intervention": name, "policy": "random", "corrections": j,
                  "calories_mae": mean[j].item()}
                 for j in range(MAX_CORRECTIONS + 1)]
    return rows


def curve(m, corrected, order, kcal, true_cal, name, policy, decode_name="soft"):
    rows = []
    for j in range(MAX_CORRECTIONS + 1):
        sel = torch.zeros_like(m, dtype=torch.bool)
        sel.scatter_(1, order[:, :j], True)
        cal = torch.where(sel, corrected, m) @ kcal
        rows.append({"decode": decode_name, "intervention": name, "policy": policy, "corrections": j,
                     "calories_mae": (cal - true_cal).abs().mean().item()})
    return rows


def plot_corrections(rows, path):
    try:
        import matplotlib
    except ImportError:
        print("matplotlib not installed; skipping", path.name, "(corrections.csv has the numbers)")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    decodes = sorted({r["decode"] for r in rows}, reverse=True)   # soft, hard
    fig, axes = plt.subplots(len(decodes), 2, figsize=(10, 3.8 * len(decodes)), sharey=True, squeeze=False)
    for row_axes, dec in zip(axes, decodes):
        for ax, name in zip(row_axes, ("presence", "mass")):
            sel = [r for r in rows if r["decode"] == dec and r["intervention"] == name]
            for policy in sorted({r["policy"] for r in sel}):
                pts = [r for r in sel if r["policy"] == policy]
                ax.plot([r["corrections"] for r in pts], [r["calories_mae"] for r in pts], marker="o",
                        label=policy, linestyle="--" if policy == "oracle" else "-")
            ax.set_title(f"{name} correction ({dec} decode)")
            ax.set_xlabel("ingredients corrected")
            ax.legend(fontsize=8)
        row_axes[0].set_ylabel("calorie MAE (kcal)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ----- main -----

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--ckpt", help="ingredient model checkpoint")
    group.add_argument("--baseline_ckpt", help="baseline/ checkpoint to rescore on the manifests")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--root", default=str(REPO / "data"))
    ap.add_argument("--views", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    device = get_device()
    ckpt_path = Path(args.ckpt or args.baseline_ckpt)
    out_dir = ckpt_path.parent / f"eval_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ingredient = args.ckpt is not None

    if ingredient:
        model, vocab = load_ingredient(ckpt_path, args.root, device)
        per_gram = vocab.per_gram.float()
        tau_path = ckpt_path.parent / "tau.json"
    else:
        model, mean, std = load_baseline(ckpt_path, device)

    results = {}
    for k in sorted(args.views):
        ds = ManifestViews(args.root, args.split, k=k)
        loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers,
                            shuffle=False, collate_fn=manifest_collate)
        results[k] = predict(model, loader, vocab, device) if ingredient else \
            predict_baseline(model, loader, mean, std, device)
    k_max = max(results)

    tau = None
    if ingredient:
        if args.split == "val":
            tau, scores = tune_tau(results[k_max], per_gram)
            tau_path.write_text(json.dumps({"tau": tau, "views": k_max, "val_calories_mae": scores}, indent=2))
            print(f"tuned tau={tau} on val (k={k_max}), saved {tau_path}")
        elif tau_path.exists():
            tau = json.loads(tau_path.read_text())["tau"]
            print(f"using val-tuned tau={tau}")
        else:
            raise SystemExit(f"no {tau_path}: run --split val first, so tau is not tuned on test")

    rows = []
    for k, res in results.items():
        for name, keep in subset_masks(res).items():
            if keep.sum() == 0:
                continue
            sub = pick(res, keep)
            row = {"views": k, "subset": name, "n_dishes": int(keep.sum())}
            if ingredient:
                m_soft, n_soft = decode(per_gram, sub["p"], sub["r"])
                _, n_hard = decode(per_gram, sub["p"], sub["r"], tau)
                row.update(nutrient_metrics(n_soft, sub["totals"]))
                row.update(nutrient_metrics(n_hard, sub["totals"], prefix="hard_"))
                row.update(ingredient_metrics(sub["p"], m_soft, sub["present"], sub["grams"], tau))
            else:
                row.update(nutrient_metrics(sub["nutrients"], sub["totals"]))
            rows.append(row)
        r = next(x for x in rows if x["views"] == k and x["subset"] == "all")
        extra = f" (hard {r['hard_calories_mae']:.1f})" if ingredient else ""
        print(f"k={k}: calorie MAE {r['calories_mae']:.1f} kcal{extra}, bias {r['calories_bias']:+.1f}, "
              f"{r['calories_mae_pct_of_mean']:.1f}% of mean")

    cols = list(dict.fromkeys(c for row in rows for c in row))
    with open(out_dir / "metrics_vs_views.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    final = {r["subset"]: r for r in rows if r["views"] == k_max}
    (out_dir / "metrics.json").write_text(json.dumps(
        {"ckpt": str(ckpt_path), "split": args.split, "views": k_max, "tau": tau, "subsets": final}, indent=2))

    if ingredient:
        corr = correction_curves(results[k_max], per_gram) + correction_curves(results[k_max], per_gram, tau)
        with open(out_dir / "corrections.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(corr[0]))
            w.writeheader()
            w.writerows(corr)
        plot_corrections(corr, out_dir / "corrections.png")
        for dec in ("soft", "hard"):
            for name in ("presence", "mass"):
                sel = [r for r in corr if r["decode"] == dec and r["intervention"] == name]
                start = next(r["calories_mae"] for r in sel if r["corrections"] == 0)
                line = ", ".join(f"{p} {next(r['calories_mae'] for r in sel if r['policy'] == p and r['corrections'] == MAX_CORRECTIONS):.1f}"
                                 for p in sorted({r["policy"] for r in sel}))
                print(f"{dec} {name} correction, calorie MAE {start:.1f} -> after {MAX_CORRECTIONS}: {line}")
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
