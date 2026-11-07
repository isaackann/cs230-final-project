# runs a few experiments in a row, python3 sweep.py --name freeze --epochs 15
# --dry_run just prints them, finished runs get skipped
import argparse
import itertools
import os
from dataclasses import asdict

from config import Config
from train import main as train_main

# field -> list of values to trry
SWEEPS = {
    "freeze": {"freeze_mode": ["frozen", "layer4", "full"]},
    "lr": {"lr": [1e-3, 3e-4, 1e-4, 3e-5]},
    "bs_wd": {"batch_size": [8, 16, 32], "weight_decay": [0.0, 1e-4, 1e-2]},
    "backbone_lr": {"backbone_lr_mult": [1.0, 0.3, 0.1, 0.03]},
}


def make_run_name(sweep_name, combo):
    parts = [sweep_name]
    for key, val in combo.items():
        parts.append(key + str(val))
    return "_".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, choices=list(SWEEPS.keys()))
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--tag", default="")
    known, rest = parser.parse_known_args()

    base = Config()
    # rest of the flags are the fixed settings
    i = 0
    while i < len(rest):
        key = rest[i].lstrip("-")
        val = rest[i + 1]
        old = getattr(base, key)
        if isinstance(old, bool):
            new = val.lower() in ["1", "true", "yes"]
        else:
            new = type(old)(val)
        setattr(base, key, new)
        i += 2

    grid = SWEEPS[known.name]
    keys = list(grid.keys())
    combos = list(itertools.product(*[grid[k] for k in keys]))
    print("sweep", known.name, "has", len(combos), "runs")
    print("fixed settings", asdict(base))

    for values in combos:
        combo = dict(zip(keys, values))
        cfg_dict = asdict(base)
        cfg_dict.update(combo)
        name = make_run_name(known.name, combo)
        if known.tag:
            name = known.tag + "_" + name
        if "freeze_mode" not in combo:
            name = name + "_" + cfg_dict["freeze_mode"]
        cfg_dict["run_name"] = name
        cfg = Config(**cfg_dict)

        summary_path = os.path.join(cfg.out_root, cfg.run_name, "summary.json")
        if os.path.exists(summary_path):
            print("skipping", name, "(already done)")
            continue

        print("\n=== running", name)
        if known.dry_run:
            print(combo)
            continue
        train_main(cfg)


if __name__ == "__main__":
    main()
