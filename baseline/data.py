# datasets. fake one, my small local subset, and the real one
import csv
import os

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD, TARGET_NAMES


class SyntheticMultiViewDataset(Dataset):
    def __init__(self, n=32, num_views=4, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.images = torch.randn(n, num_views, 3, IMG_SIZE, IMG_SIZE, generator=g)
        scale = torch.tensor([300.0, 15.0, 25.0, 12.0])
        offset = torch.tensor([250.0, 15.0, 25.0, 12.0])
        self.labels = torch.rand(n, 4, generator=g) * scale + offset

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.images[i], self.labels[i]


class FrameFolderDataset(Dataset):
    # reads the small subset from prepare_subset.py (labels.csv + frames/<dish_id>/camera_A.jpg ...)
    def __init__(self, data_dir, split, num_views=4):
        self.data_dir = data_dir
        self.num_views = num_views
        self.cams = ["A", "B", "C", "D"][:num_views]

        self.dish_ids = []
        self.labels = []
        with open(os.path.join(data_dir, "labels.csv")) as f:
            for row in csv.DictReader(f):
                if row["split"] != split:
                    continue
                self.dish_ids.append(row["dish_id"])
                label = [float(row[name]) for name in TARGET_NAMES]
                self.labels.append(label)
        self.labels = torch.tensor(self.labels, dtype=torch.float32)

        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.dish_ids)

    def __getitem__(self, i):
        dish_id = self.dish_ids[i]
        views = []
        for cam in self.cams:
            path = os.path.join(self.data_dir, "frames", dish_id, "camera_" + cam + ".jpg")
            img = Image.open(path).convert("RGB")
            views.append(self.tf(img))
        images = torch.stack(views)          # (V, 3, 224, 224)
        return images, self.labels[i]


def build_datasets(cfg):
    if cfg.data == "synthetic":
        train_ds = SyntheticMultiViewDataset(n=32, num_views=cfg.num_views, seed=cfg.seed)
        val_ds = SyntheticMultiViewDataset(n=16, num_views=cfg.num_views, seed=cfg.seed + 1)
        return train_ds, val_ds
    if cfg.data == "subset":
        train_ds = FrameFolderDataset(cfg.data_dir, "train", cfg.num_views)
        val_ds = FrameFolderDataset(cfg.data_dir, "val", cfg.num_views)
        return train_ds, val_ds
    if cfg.data == "isaac":
        train_ds = build_isaac_split(cfg, "train", views=(cfg.min_train_views, cfg.num_views))
        val_ds = build_isaac_split(cfg, "val", views=cfg.val_views)
        return train_ds, val_ds
    raise NotImplementedError("unknown data option " + cfg.data)


def build_test_dataset(cfg):
    # only for the final eval
    if cfg.data == "subset":
        return FrameFolderDataset(cfg.data_dir, "test", cfg.num_views)
    if cfg.data == "isaac":
        return build_isaac_split(cfg, "test", views=cfg.val_views)
    raise NotImplementedError("no test set for " + cfg.data)


# every dataset gives the same batch dict so train and evaluate dont care wich one it is
def collate_simple(batch):
    images = torch.stack([b[0] for b in batch])
    labels = torch.stack([b[1] for b in batch])
    n = len(batch)
    num_views = images.shape[1]
    mask = torch.ones(n, num_views, dtype=torch.bool)
    return {
        "images": images,
        "mask": mask,
        "labels": labels,
        "twin_in_train": torch.zeros(n, dtype=torch.long),
        "label_ok": torch.ones(n, dtype=torch.long),
        "dish_ids": [""] * n,
    }


# the real datasets totals are calories, mass, fat, carb, protein
# mine are calories, protein, carbs, fat so columns 0, 4, 3, 2
ISAAC_TO_OURS = [0, 4, 3, 2]


def collate_isaac(batch):
    from dataset import collate as isaac_collate
    b = isaac_collate(batch)
    labels = b["totals"][:, ISAAC_TO_OURS]
    return {
        "images": b["images"],
        "mask": b["mask"],
        "labels": labels,
        "twin_in_train": b["twin_in_train"],
        "label_ok": b["label_ok"],
        "dish_ids": b["dish_ids"],
    }


def get_collate(cfg):
    if cfg.data == "isaac":
        return collate_isaac
    return collate_simple


def _isaac_class(cfg):
    import sys
    repo = os.path.join(os.path.expanduser(cfg.isaac_repo), "training")
    if repo not in sys.path:
        sys.path.append(repo)
    from dataset import Nutrition5kViews
    return Nutrition5kViews


def build_isaac_split(cfg, split, views):
    cls = _isaac_class(cfg)
    ds = cls(cfg.isaac_root, split, views=views, seed=cfg.seed)
    ds.target_mean = ds.totals_mean[ISAAC_TO_OURS]
    ds.target_std = ds.totals_std[ISAAC_TO_OURS]
    print("isaac split", split, "dishes", len(ds), "views", views)
    return ds


def build_eval_dataset(cfg, split, k):
    if cfg.data == "isaac":
        return build_isaac_split(cfg, split, views=k)
    if split == "test":
        return build_test_dataset(cfg)
    return build_datasets(cfg)[1]
