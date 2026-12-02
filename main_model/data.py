# data for the main model. uses the shared dataset (training/dataset.py), same as the baseline,
# and also passes the ingredient targets (present, grams) through to training
import os
import sys

import torch

# the dataset's totals are calories, mass, fat, carb, protein -> ours: calories, protein, carbs, fat
TOTALS_TO_OURS = [0, 4, 3, 2]
# the per gram table is calories, fat, carb, protein -> ours
PER_GRAM_TO_OURS = [0, 3, 2, 1]


def _dataset_module(repo):
    path = os.path.join(os.path.expanduser(repo), "training")
    if path not in sys.path:
        sys.path.append(path)
    import dataset
    return dataset


def build_split(cfg, split, views):
    # views: an int for a fixed number of frames, or (lo, hi) for a random number (train)
    ds = _dataset_module(cfg.isaac_repo).Nutrition5kViews(cfg.isaac_root, split, views=views,
                                                           seed=cfg.seed)
    print("split", split, "dishes", len(ds), "views", views)
    return ds


def build_datasets(cfg):
    train_ds = build_split(cfg, "train", (cfg.min_train_views, cfg.num_views))
    val_ds = build_split(cfg, "val", cfg.val_views)
    return train_ds, val_ds


def target_stats(train_ds):
    # train mean and std of the 4 targets, used to scale the nutrient loss
    return train_ds.totals_mean[TOTALS_TO_OURS].float(), train_ds.totals_std[TOTALS_TO_OURS].float()


def collate(batch):
    from dataset import collate as dataset_collate
    b = dataset_collate(batch)
    return {
        "images": b["images"],                       # (B, V, 3, 224, 224), zeros where padded
        "mask": b["mask"],                           # (B, V) true for real frames
        "labels": b["totals"][:, TOTALS_TO_OURS],    # (B, 4) calories, protein, carbs, fat
        "present": b["present"],                     # (B, 555) 1 if the ingredient is in the dish
        "grams": b["grams"],                         # (B, 555) grams per ingredient, 0 if absent
        "twin_in_train": b["twin_in_train"],
        "label_ok": b["label_ok"],
        "dish_ids": b["dish_ids"],
    }


def ingredient_stats(train_ds, min_count):
    """which ingredients to model, and their starting values. train split only.

    returns per_gram (K, 4) in our target order, ingr_idx (K,) positions in the 555 list,
    prior (K,) share of train dishes with the ingredient, typical_grams (K,) average grams
    when present, and mass_scale (average grams of any present ingredient).
    """
    present = torch.stack([d["present"] for d in train_ds.dishes])   # (N, 555)
    grams = torch.stack([d["grams"] for d in train_ds.dishes])
    count = present.sum(dim=0)
    ingr_idx = torch.nonzero(count >= min_count).squeeze(1)

    count = count[ingr_idx]
    mass_scale = grams[present > 0].mean().item()
    # ingredients never seen in train (only if min_count is 0) get the overall average
    typical = torch.full((len(ingr_idx),), mass_scale)
    seen = count > 0
    typical[seen] = grams[:, ingr_idx].sum(dim=0)[seen] / count[seen]

    return {
        "per_gram": train_ds.ingredients.per_gram[ingr_idx][:, PER_GRAM_TO_OURS],
        "ingr_idx": ingr_idx,
        "prior": count / present.shape[0],
        "typical_grams": typical,
        "mass_scale": mass_scale,
    }
