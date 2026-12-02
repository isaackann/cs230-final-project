# config for the baseline
# keep the target order in one place so everyone matches
from dataclasses import dataclass

# order of the 4 labels everywere (calories kcal, others in grams)
TARGET_NAMES = ["calories", "protein", "carbs", "fat"]
TARGET_UNITS = ["kcal", "g", "g", "g"]

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# need the type hints or dataclass wont see the fields
@dataclass
class Config:
    run_name: str = "test"

    num_views: int = 4
    freeze_mode: str = "layer4"      # frozen, layer4 or full
    hidden_dim: int = 512
    dropout: float = 0.2
    pretrained: bool = True

    lr: float = 1e-4
    weight_decay: float = 1e-4
    backbone_lr_mult: float = 1.0    # lr for the unfrozen resnet part = lr * this (head uses lr)
    lr_schedule: str = "none"        # none (fixed lr) or cosine (lr decays to ~0 by the last epoch)
    batch_size: int = 8
    epochs: int = 10
    seed: int = 0
    min_train_views: int = 1         # random number of views per batch during train
    best_metric: str = "val_loss"    # which val number decides the best checkpoint

    data: str = "synthetic"          # synthetic, subset (my small one) or isaac
    data_dir: str = "data/subset"
    isaac_root: str = "data/bucket"  # local copy of the s3 bucket (index/v1, metadata, frames)
    isaac_repo: str = "~/cs230_project"   # where the dataset repo is cloned
    val_views: int = 4               # frames per dish for val (fixed seeded draw)
    num_workers: int = 0

    out_root: str = "runs"
