"""Lookup oracles and fixed evaluation frame manifests for the ingredient model.

1. Oracle: ground-truth ingredient grams times the per-gram table, compared with
   the dish labels. With the full train vocabulary this should be exact on
   label_ok dishes, except test dishes with ingredients never seen in train
   (no train-vocabulary model can predict those). Collapsing rare ingredients into one "other" density is
   reported for comparison, overall and on the dishes that contain tail ingredients.

2. Manifests: for each val/test dish, one ordered list of 4 frames. Evaluating
   at k frames uses the first k, so the k=1, 2, 4 draws are nested. The frames come
   from one camera group (a neighbor pair when the dish has one) and alternate
   cameras, because frames from the same camera are nearly identical.
   Both models read these files, so they are scored on the same frames.

Examples:
    .venv/bin/python model/oracle.py --root data
    .venv/bin/python model/oracle.py --root data --manifest_dir model/manifests
"""

import argparse
import json
import random
import sys
import zlib
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from dataset import Nutrition5kViews  # noqa: E402

NUTRIENT_COLS = [0, 2, 3, 4]  # calories, fat, carb, protein in dataset TARGETS order
MANIFEST_FRAMES = 4


def train_vocabulary(train_ds):
    """Ingredient indices that appear in train, with dish counts and total grams."""
    present = torch.stack([d["present"] for d in train_ds.dishes])
    grams = torch.stack([d["grams"] for d in train_ds.dishes])
    return present.sum(0), grams.sum(0)


def oracle_errors(ds, per_gram, keep, tail_density):
    """Signed calorie/nutrient errors when every non-kept ingredient gets tail_density."""
    errs, has_tail = [], []
    for d in ds.dishes:
        g = d["grams"]
        pred = g[keep] @ per_gram[keep] + g[~keep].sum() * tail_density
        errs.append(pred - d["totals"][NUTRIENT_COLS])
        has_tail.append(bool((g[~keep] > 0).any()))
    return torch.stack(errs), torch.tensor(has_tail)


def describe(e):
    a = e.abs()
    return (f"MAE {a.mean():7.2f}  bias {e.mean():+7.2f}  "
            f"p95 {a.quantile(0.95):7.1f}  max {a.max():7.1f}")


def run_oracles(train_ds, eval_sets, min_dishes):
    counts, mass = train_vocabulary(train_ds)
    per_gram = train_ds.ingredients.per_gram
    print(f"train: {len(train_ds)} dishes, {int((counts > 0).sum())} ingredients present")

    for n_min in min_dishes:
        keep = counts >= n_min
        tail = (~keep) & (counts > 0)
        tail_density = (mass[tail] @ per_gram[tail]) / mass[tail].sum().clamp(min=1e-9)
        label = "full vocabulary" if n_min == 1 else f"N>={n_min} + other"
        print(f"\n{label}: K={int(keep.sum())}, train mass covered "
              f"{mass[keep].sum() / mass.sum():.3f}")
        for name, ds in eval_sets.items():
            errs, has_tail = oracle_errors(ds, per_gram, keep, tail_density)
            ok = torch.tensor([d["label_ok"] == 1 for d in ds.dishes])
            print(f"  {name:12s} n={len(ds):4d} kcal {describe(errs[:, 0])}")
            if (~ok).any():
                print(f"  {name + ' ok':12s} n={int(ok.sum()):4d} kcal {describe(errs[ok, 0])}")
            if has_tail.any():
                sub = "  unseen ingr" if n_min == 1 else "  tail dishes"
                print(f"  {sub:12s} n={int(has_tail.sum()):4d} kcal "
                      f"{describe(errs[has_tail, 0])}")


def build_manifest(ds, seed):
    """Fixed, nested frame order per dish (see module docstring)."""
    out = {}
    for d in ds.dishes:
        rng = random.Random(zlib.crc32(f"{seed}/{d['dish_id']}/manifest".encode()))
        pairs = [g for g in d["groups"] if len(g) == 2]
        group = rng.choice(pairs or d["groups"])
        per_cam = {c: rng.sample(d["frames"][c], len(d["frames"][c])) for c in group}
        order = []
        while len(order) < MANIFEST_FRAMES and any(per_cam.values()):
            for c in group:
                if per_cam[c] and len(order) < MANIFEST_FRAMES:
                    order.append([c, per_cam[c].pop()])
        out[d["dish_id"]] = order
    return out


def unseen_flags(ds, counts):
    """Dish ids whose ground truth contains an ingredient never seen in train."""
    unseen = counts == 0
    return sorted(d["dish_id"] for d in ds.dishes if bool((d["present"].bool() & unseen).any()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data")
    p.add_argument("--min_dishes", type=int, nargs="+", default=[1, 5, 10, 20])
    p.add_argument("--manifest_dir", help="write <split>.json frame manifests here")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    train = Nutrition5kViews(args.root, "train", augment=False)
    eval_sets = {s: Nutrition5kViews(args.root, s, augment=False) for s in ("val", "test")}
    run_oracles(train, eval_sets, args.min_dishes)

    counts, _ = train_vocabulary(train)
    for name, ds in eval_sets.items():
        print(f"\n{name}: {len(unseen_flags(ds, counts))} dishes contain an ingredient unseen in train")

    if args.manifest_dir:
        out = Path(args.manifest_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, ds in eval_sets.items():
            manifest = {
                "seed": args.seed,
                "frames": build_manifest(ds, args.seed),
                "unseen_ingredient_dishes": unseen_flags(ds, counts),
            }
            (out / f"{name}.json").write_text(json.dumps(manifest, indent=1))
            n_two_cams = sum(len({c for c, _ in f[:2]}) == 2 for f in manifest["frames"].values())
            print(f"wrote {out / name}.json: {len(manifest['frames'])} dishes, "
                  f"{n_two_cams} with two cameras in the first 2 frames")


if __name__ == "__main__":
    main()
