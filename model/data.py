"""Datasets for the ingredient model.

Training uses training/dataset.py as is: a random camera group and 1-4 random frames.
Evaluation uses ManifestViews: the first k frames of each dish's fixed list in
model/manifests/<split>.json (written by oracle.py). The k=1, 2, 4 frames are
nested, and every model is scored on the same frames.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training"))
from dataset import Nutrition5kViews, collate  # noqa: E402,F401

MANIFEST_DIR = REPO / "model" / "manifests"


class ManifestViews(Nutrition5kViews):
    """Nutrition5kViews whose frames come from a manifest instead of a random draw."""

    def __init__(self, root, split, k, manifest_dir=MANIFEST_DIR, **kw):
        super().__init__(root, split, views=k, augment=False, **kw)
        manifest = json.loads((Path(manifest_dir) / f"{split}.json").read_text())
        self.manifest = manifest["frames"]
        self.unseen = set(manifest["unseen_ingredient_dishes"])
        self.k = k
        missing = [d["dish_id"] for d in self.dishes if d["dish_id"] not in self.manifest]
        if missing:
            raise ValueError(f"{len(missing)} {split} dishes are not in the manifest, "
                             f"e.g. {missing[0]}; rerun oracle.py")

    def sample_frames(self, dish, rng):
        return [tuple(cf) for cf in self.manifest[dish["dish_id"]][: self.k]]

    def __getitem__(self, i):
        item = super().__getitem__(i)
        item["unseen"] = int(item["dish_id"] in self.unseen)
        return item


def manifest_collate(batch):
    import torch
    out = collate(batch)
    out["unseen"] = torch.tensor([ex["unseen"] for ex in batch])
    return out
