"""Nutrition5k multi-view dataset.

Reads a local copy of the project bucket:

    <root>/index/v1/{dishes,views}.csv, label_stats.json
    <root>/metadata/metadata/dish_metadata_cafe1.csv     per-dish ingredients and grams
    <root>/metadata/metadata/ingredients_metadata.csv    nutrients per gram, by ingredient
    <root>/frames/256px/<dish_id>/camera_X_fNNNNN.jpg

Each example is 1-4 frames of one dish from one camera or two neighbor cameras
(A+B, B+C, C+D, D+A). This keeps the POV more consistent. 

Training draws a random count and random frames each time. Evaluation uses a 
fixed count and a fixed, seeded draw per dish so runs compare on the same views.

Every example carries targets for both models:

    totals, totals_z   (5,) calories, mass, fat, carb, protein; raw and
                            standardized with the train mean/std (baseline)
    present            (K,) multi-hot over all ingredients (classification head)
    grams              (K,) grams per ingredient, 0 where absent (mass head)

IngredientTable.per_gram is the (K, 4) table a_kj of calories, fat, carb and
protein per gram, for computing n_j = sum_k m_k a_kj in the consistency loss.

Examples:
    python training/dataset.py --root data --split train --n 8
    python training/dataset.py --root data --split test --views 2 --n 8
"""

import csv
import json
import random
import zlib
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_jpeg, read_file
from torchvision.transforms import v2

TARGETS = ["calories", "mass", "fat", "carb", "protein"]
NUTRIENTS = ["calories", "fat", "carb", "protein"]  # what a_kj gives per gram
CAMERAS = "ABCD"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class IngredientTable:
    """All Nutrition5k ingredients (sorted by ID) and their nutrients per gram."""

    def __init__(self, path):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        rows.sort(key=lambda r: int(r["id"]))

        self.ids = [int(r["id"]) for r in rows]
        self.names = [r["ingr"] for r in rows]
        cols = ["cal/g", "fat(g)", "carb(g)", "protein(g)"]  # Same order as NUTRIENTS
        self.per_gram = torch.tensor([[float(r[c]) for c in cols] for r in rows])

        # Map ID to index in self.ids, self.names, and self.per_gram
        self.index = {ingredient_id: k for k, ingredient_id in enumerate(self.ids)}  

    def __len__(self):
        return len(self.ids)


def parse_dish_ingredients(path):
    """
    Map dish_id -> {ingredient id: grams}. 
    Each row has 6 fixed columns, then an additional 7 columns per ingredient.
    """

    out = {}

    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row or not row[0]: continue
            dish_id = row[0]

            # Accumulate # grams of each ingredient in this dish
            grams = {}
            for i in range(6, len(row) - 6, 7):
                ingr = int(row[i].removeprefix("ingr_"))
                grams[ingr] = grams.get(ingr, 0.0) + float(row[i + 2])
            
            out[dish_id] = grams
    
    return out


def neighbor_groups(cameras):
    """Camera sets a sample can come from: single cameras and neighboring pairs."""
    groups = [c for c in cameras]
    for a, b in zip(CAMERAS, CAMERAS[1:] + CAMERAS[0]):
        if a in cameras and b in cameras:
            groups.append(a + b)
    return groups


def train_transform(size=224):
    """Apply normalization + data augmentation for training set"""
    return v2.Compose([
        v2.RandomCrop(size),
        v2.RandomHorizontalFlip(),
        v2.RandomApply([v2.RandomRotation((180, 180))], p=0.5),                  # Some cameras are mounted upside down
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),  # Varied white balance in some photos
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),                               # Normalize by ImageNet stats
    ])


def eval_transform(size=224):
    """Only apply normalization for evals"""
    return v2.Compose([
        v2.CenterCrop(size),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class Nutrition5kViews(Dataset):
    """One example per dish: several frames plus dish/ingredient-level targets.

    split:          "train", "val" or "test"
    views:          int for a fixed number of frames, or (lo, hi) to draw one
                    uniformly per example. Set views=k explicitly for evaluation.
    augment:        if True, apply random frame draws and image augmentation; 
                    otherwise a fixed draw per dish (from `seed`) and a center crop.
                    Default: only for train.
    keep_flagged:   keep dishes with label_ok=0. Default: only for test,
                    which reports metrics with and without them.
    max_mass_gap:   also set label_ok=0 when the ingredient grams miss the dish
                    mass by more than this (g). Catches typos like 3,324 g of
                    asparagus on a 134 g plate that the index flags miss.
    """

    def __init__(self, root, split, views=(1, 4), augment=None, keep_flagged=None,
                 index="index/v1", size=256, seed=0, crop=224, max_mass_gap=50.0):
        root = Path(root)
        self.frames_dir = root / f"frames/{size}px"
        self.augment = split == "train" if augment is None else augment
        self.views = (views, views) if isinstance(views, int) else tuple(views)
        self.seed = seed
        self.transform = train_transform(crop) if self.augment else eval_transform(crop)
        keep_flagged = split == "test" if keep_flagged is None else keep_flagged

        self.ingredients = IngredientTable(root / "metadata/metadata/ingredients_metadata.csv")
        dish_grams = parse_dish_ingredients(root / "metadata/metadata/dish_metadata_cafe1.csv")
        stats = json.loads((root / index / "label_stats.json").read_text())
        self.totals_mean = torch.tensor([stats[t]["mean"] for t in TARGETS])
        self.totals_std = torch.tensor([stats[t]["std"] for t in TARGETS])

        frames = {}
        with open(root / index / "views.csv", newline="") as f:
            for r in csv.DictReader(f):
                if r["split"] == split:
                    frames.setdefault(r["dish_id"], {})[r["camera"]] = r["files"].split()

        self.dishes = []
        with open(root / index / "dishes.csv", newline="") as f:
            for r in csv.DictReader(f):
                if r["split"] != split: continue
                dish_id = r["dish_id"]
                present = torch.zeros(len(self.ingredients))
                grams = torch.zeros(len(self.ingredients))
                for ingr, g in dish_grams[dish_id].items():
                    k = self.ingredients.index[ingr]
                    present[k] = 1.0
                    grams[k] = g
                label_ok = r["label_ok"] == "1" and abs(grams.sum() - float(r["mass"])) <= max_mass_gap
                if not keep_flagged and not label_ok:
                    continue
                self.dishes.append({
                    "dish_id": dish_id,
                    "frames": frames[dish_id],
                    "groups": neighbor_groups(r["cameras"]),
                    "totals": torch.tensor([float(r[t]) for t in TARGETS]),
                    "present": present,
                    "grams": grams,
                    "label_ok": int(label_ok),
                    "twin_in_train": int(r["twin_in_train"]),
                })

    def __len__(self):
        return len(self.dishes)

    def sample_frames(self, dish, rng):
        """Pick a camera group, then 1-4 distinct frames from it."""
        group = rng.choice(dish["groups"])
        pool = [(c, f) for c in group for f in dish["frames"][c]]
        n = min(rng.randint(*self.views), len(pool))
        return rng.sample(pool, n)

    def __getitem__(self, i):
        dish = self.dishes[i]

        # Use the same views per dish on every epoch/run in eval mode
        rng = random.Random() if self.augment else \
              random.Random(zlib.crc32(f"{self.seed}/{dish['dish_id']}/{self.views}".encode()))
        picks = self.sample_frames(dish, rng)
        images = torch.stack([
            self.transform(decode_jpeg(read_file(str(self.frames_dir / dish["dish_id"] / f)),
                                       mode=ImageReadMode.RGB))
            for _, f in picks
        ])
        return {
            "images": images,  # (n, 3, crop, crop)
            "cameras": "".join(c for c, _ in picks),
            "dish_id": dish["dish_id"],
            "totals": dish["totals"],
            "totals_z": (dish["totals"] - self.totals_mean) / self.totals_std,
            "present": dish["present"],
            "grams": dish["grams"],
            "label_ok": dish["label_ok"],
            "twin_in_train": dish["twin_in_train"],
        }


def collate(batch):
    """Pad to the most frames in the batch; mask[b, v] is True for real frames."""
    n_max = max(len(b["images"]) for b in batch)
    images = torch.zeros(len(batch), n_max, *batch[0]["images"].shape[1:])
    mask = torch.zeros(len(batch), n_max, dtype=torch.bool)
    for b, ex in enumerate(batch):
        n = len(ex["images"])
        images[b, :n] = ex["images"]
        mask[b, :n] = True
    out = {"images": images, "mask": mask}
    for key in ("totals", "totals_z", "present", "grams"):
        out[key] = torch.stack([ex[key] for ex in batch])
    for key in ("label_ok", "twin_in_train"):
        out[key] = torch.tensor([ex[key] for ex in batch])
    out["cameras"] = [ex["cameras"] for ex in batch]
    out["dish_ids"] = [ex["dish_id"] for ex in batch]

    return out


def main():
    """Print dataset stats and save a contact sheet of a few examples for review."""
    import argparse

    from torch.utils.data import DataLoader
    from torchvision.utils import save_image

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data")
    p.add_argument("--split", default="train")
    p.add_argument("--views", type=int, help="fixed number of frames (default: 1-4)")
    p.add_argument("--n", type=int, default=8, help="examples in the contact sheet")
    p.add_argument("--out", default="out/dataset_check")
    args = p.parse_args()

    ds = Nutrition5kViews(args.root, args.split, views=args.views or (1, 4))
    present = torch.stack([d["present"] for d in ds.dishes])
    print(f"{args.split}: {len(ds)} dishes, {len(ds.ingredients)} ingredients in table, "
          f"{int((present.sum(0) > 0).sum())} appear in this split, "
          f"{present.sum(1).mean():.1f} per dish on average")

    # Ingredient grams should add up to the dish mass, and grams x a_kj to the totals.
    gaps = []
    for d in ds.dishes:
        mass = d["grams"].sum()
        nutr = d["grams"] @ ds.ingredients.per_gram
        gaps.append(torch.cat([(mass - d["totals"][1]).abs()[None],
                               (nutr - d["totals"][[0, 2, 3, 4]]).abs()]))
    gaps = torch.stack(gaps)
    for j, name in enumerate(["mass", *NUTRIENTS]):
        print(f"  |sum_k grams*a_kj - total| for {name:8s}: median {gaps[:, j].median():7.2f}, "
              f"p95 {gaps[:, j].quantile(0.95):7.2f}, max {gaps[:, j].max():8.2f}")

    loader = DataLoader(ds, batch_size=args.n, shuffle=ds.augment, collate_fn=collate)
    batch = next(iter(loader))
    print("batch:", {k: tuple(v.shape) if torch.is_tensor(v) else v for k, v in batch.items()
                     if k not in ("totals_z",)})

    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    tiles = torch.ones(args.n, 4, *batch["images"].shape[2:])  # white tiles where fewer frames
    n = batch["images"].shape[1]
    tiles[:, :n] = torch.where(batch["mask"][:, :, None, None, None], batch["images"] * std + mean, 1.0)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    sheet = Path(args.out) / f"{args.split}_v{args.views or 'rand'}.jpg"
    save_image(tiles.flatten(0, 1).clamp(0, 1), sheet, nrow=4, padding=4, pad_value=1)
    print(f"saved {sheet} (one row per example):")
    for b in range(args.n):
        names = [ds.ingredients.names[k] for k in batch["present"][b].nonzero().flatten()]
        cal, mass = batch["totals"][b, 0].item(), batch["totals"][b, 1].item()
        print(f"  {batch['dish_ids'][b]} cams={batch['cameras'][b]:4s} {cal:6.0f} kcal {mass:5.0f} g  "
              f"{', '.join(names[:6])}{' ...' if len(names) > 6 else ''}")


if __name__ == "__main__":
    main()
