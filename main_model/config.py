# config for the main model. every field is also a command line flag (see train.py)
# settings shared with the baseline have the same names, meanings and defaults
from dataclasses import dataclass

# same target order as the baseline (calories in kcal, the rest in grams)
TARGET_NAMES = ["calories", "protein", "carbs", "fat"]
TARGET_UNITS = ["kcal", "g", "g", "g"]


@dataclass
class Config:
    run_name: str = "main_test"

    # backbone, same as the baseline
    freeze_mode: str = "layer4"      # frozen, layer4 or full
    pretrained: bool = True
    dropout: float = 0.2

    # ingredient attention and heads
    token_mode: str = "view"         # view: one token per frame. spatial: 7x7 grid tokens per frame
    attn_dim: int = 512              # size of the view tokens and ingredient queries
    attn_heads: int = 8
    ingr_hidden: int = 128           # hidden size of the presence and mass heads
    min_ingr_count: int = 1          # only model ingredients seen in at least this many train dishes

    # loss = bce(presence) + lambda_mass * gram error + lambda_nutr * nutrient error
    #        + lambda_absent * grams put on ingredients that are not in the dish
    pos_weight: float = 10.0         # bce weight on present ingredients (only ~1% of labels are 1)
    lambda_mass: float = 1.0
    lambda_nutr: float = 1.0
    lambda_absent: float = 0.0       # 0 = off. pushes presence down on absent ingredients
    nutr_start_epoch: int = 1        # two-stage training: nutrient loss is off before this epoch
                                     # (1 = on from the start, i.e. one stage)

    # hybrid head: nutrients = ingredient lookup + a small direct correction
    hybrid: bool = False             # add the correction head
    lambda_corr: float = 0.1         # L1 penalty on the correction (in train std units), keeps
                                     # it small so the lookup does most of the work

    # training, same as the baseline
    lr: float = 1e-4
    weight_decay: float = 1e-4
    backbone_lr_mult: float = 1.0    # lr for the unfrozen resnet part = lr * this
    lr_schedule: str = "none"        # none (fixed lr) or cosine (lr decays to ~0 by the last epoch)
    batch_size: int = 8
    epochs: int = 10
    seed: int = 0
    best_metric: str = "val_loss"    # val_loss or calories_mae, protein_mae, ...

    # data, same as the baseline
    num_views: int = 4               # train uses min_train_views..num_views frames per dish
    min_train_views: int = 1
    val_views: int = 4               # frames per dish for val (fixed seeded draw)
    num_workers: int = 0
    isaac_root: str = "data/bucket"  # local copy of the s3 bucket (index/v1, metadata, frames)
    isaac_repo: str = ".."           # repo root, which has training/dataset.py

    out_root: str = "runs"
