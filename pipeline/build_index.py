"""Build the training index from per-dish manifests, labels and official splits.

Reads from project bucket (or any s3:// prefix / local dir with the same layout):

    frames/<size>px/<dish_id>/manifest.json
    metadata/metadata/dish_metadata_cafe1.csv
    metadata/dish_ids/splits/rgb_{train,test}_ids.txt

Writes to --dest:

    dishes.csv         one row per dish: split, labels, cameras, label flags
    views.csv          one row per usable camera view: frame files
    label_stats.json   train mean/std per target (dishes with label_ok only)
    report.json        counts dropped at each step

Only cafe1 dishes are indexed: the official splits cover exactly cafe1, and
cafe2 rows have mass but zero nutrient totals. Implausible labels are flagged
(label_ok=0), not dropped, so test results can be reported with and without them.

Dishes with identical labels (mostly the same plate scanned twice) share a
group_id. Validation is carved from official train by group, so it has no
twins in train or test. The official test split is kept as is for comparison
with the paper; test dishes with a twin in train get twin_in_train=1.

Examples:
    python pipeline/build_index.py --profile cs230 --dest ./out/index
    python pipeline/build_index.py --profile cs230 --dest s3://BUCKET/index/v1
"""

import argparse
import collections
import concurrent.futures as cf
import csv
import io
import json
import random
import statistics
import sys
from pathlib import Path

from extract_frames import Sink

BUCKET = "cs230-nutrition5k-859867728284-us-east-2-an"
TARGETS = ["calories", "mass", "fat", "carb", "protein"]


class Source:
    """Reads files from an s3://bucket/prefix or a local directory."""

    def __init__(self, src, profile=None):
        self.is_s3 = src.startswith("s3://")
        if self.is_s3:
            import boto3
            from botocore.config import Config

            bucket, _, prefix = src[5:].partition("/")
            self.bucket, self.prefix = bucket, prefix.strip("/")
            self.s3 = boto3.Session(profile_name=profile).client("s3", config=Config(max_pool_connections=64))
        else:
            self.root = Path(src)

    def read(self, rel):
        if not self.is_s3:
            return (self.root / rel).read_bytes()
        key = f"{self.prefix}/{rel}" if self.prefix else rel
        with self.s3.get_object(Bucket=self.bucket, Key=key)["Body"] as body:
            return body.read()

    def read_text(self, rel):
        return self.read(rel).decode()


def parse_dish_metadata(text):
    """dish_id, 5 totals, then 7 fields per ingredient (variable-length rows)."""
    labels = {}
    for row in csv.reader(io.StringIO(text)):
        if not row or not row[0]: continue
        labels[row[0]] = {
            **dict(zip(TARGETS, (float(x) for x in row[1:6]))),
            "n_ingredients": (len(row) - 6) // 7,
        }
    return labels


def label_flags(lab, max_kcal_per_g, max_mass):
    flags = []
    if lab["calories"] <= 0: flags.append("zero_calories")
    if lab["calories"] / lab["mass"] > max_kcal_per_g: flags.append("kcal_per_g")
    if lab["mass"] > max_mass: flags.append("mass")
    return flags


def build(src, frames_prefix, min_frames, max_frames, val_frac, seed, max_kcal_per_g, max_mass, workers):
    labels = parse_dish_metadata(src.read_text("metadata/metadata/dish_metadata_cafe1.csv"))
    split = {}
    for name in ("train", "test"):
        for d in src.read_text(f"metadata/dish_ids/splits/rgb_{name}_ids.txt").split():
            split[d] = name
    report = {"cafe1_dishes": len(labels), "split_dishes": len(split)}

    # Dishes with identical labels are mostly the same plate scanned twice.
    # They share a group_id; validation is a fixed random ~10% of train groups,
    # so no val dish has a label twin in train.
    first, group_of = {}, {}
    for d in sorted(labels):
        group_of[d] = first.setdefault(tuple(round(labels[d][t], 3) for t in TARGETS), d)
    sizes = collections.Counter(group_of[d] for d, s in split.items() if s == "train")
    test_groups = {group_of[d] for d, s in split.items() if s == "test"}
    train_groups = sorted(sizes)
    random.Random(seed).shuffle(train_groups)
    val_groups, n_val = set(), 0
    for g in train_groups:
        if n_val >= val_frac * sum(sizes.values()): break
        if g not in test_groups:  # keep val free of test twins too
            val_groups.add(g)
            n_val += sizes[g]
    for d, s in split.items():
        if s == "train" and group_of[d] in val_groups:
            split[d] = "val"
    groups_in_train = {group_of[d] for d, s in split.items() if s == "train"}

    def load(dish):
        try:
            return json.loads(src.read(f"{frames_prefix}/{dish}/manifest.json"))
        except Exception as e:  # missing manifest: reported, dish dropped
            return {"dish_id": dish, "error": repr(e)}

    with cf.ThreadPoolExecutor(workers) as pool:
        manifests = list(pool.map(load, sorted(split)))

    dishes, views = [], []
    dropped = {"no_manifest": [], "no_cameras": [], "no_usable_views": [], "views_out_of_range": []}
    for m in manifests:
        d = m["dish_id"]
        if "error" in m:
            dropped["no_manifest"].append(d)
            continue
        if not m["cameras"]:
            dropped["no_cameras"].append(d)
            continue
        cams = []
        for cam, info in sorted(m["cameras"].items()):
            if not min_frames <= info["n_frames"] <= max_frames:
                dropped["views_out_of_range"].append(f"{d}/{cam}:{info['n_frames']}")
                continue
            cams.append(cam)
            views.append({
                "dish_id": d, "split": split[d], "camera": cam, "n_frames": info["n_frames"],
                "files": " ".join(info["files"]),
            })
        if not cams:
            dropped["no_usable_views"].append(d)
            continue
        lab = labels[d]
        flags = label_flags(lab, max_kcal_per_g, max_mass)
        dishes.append({
            "dish_id": d, "split": split[d], **{t: lab[t] for t in TARGETS},
            "n_ingredients": lab["n_ingredients"], "cameras": "".join(cams),
            "label_ok": int(not flags), "label_flags": " ".join(flags),
            "group_id": group_of[d],
            "twin_in_train": int(split[d] == "test" and group_of[d] in groups_in_train),
        })

    ok_train = [r for r in dishes if r["split"] == "train" and r["label_ok"]]
    stats = {
        t: {"mean": statistics.fmean(r[t] for r in ok_train), "std": statistics.pstdev(r[t] for r in ok_train)}
        for t in TARGETS
    }
    stats["n_dishes"] = len(ok_train)

    report.update({k: len(v) for k, v in dropped.items()})
    report["dropped"] = dropped
    report["dishes"] = {
        s: {"total": sum(r["split"] == s for r in dishes),
            "label_ok": sum(r["split"] == s and r["label_ok"] for r in dishes)}
        for s in ("train", "val", "test")
    }
    report["dishes"]["test"]["twin_in_train"] = sum(r["twin_in_train"] for r in dishes)
    report["label_groups_with_twins"] = sum(n > 1 for n in collections.Counter(group_of.values()).values())
    report["views"] = {s: sum(v["split"] == s for v in views) for s in ("train", "val", "test")}
    report["cameras_per_dish"] = {
        n: sum(len(r["cameras"]) == n for r in dishes) for n in range(1, 5)
    }
    report["flagged"] = [
        {k: r[k] for k in ("dish_id", "split", "calories", "mass", "label_flags")}
        for r in dishes if not r["label_ok"]
    ]
    report["params"] = {
        "frames_prefix": frames_prefix, "min_frames": min_frames, "max_frames": max_frames,
        "val_frac": val_frac, "seed": seed, "max_kcal_per_g": max_kcal_per_g, "max_mass": max_mass,
    }
    return dishes, views, stats, report


def to_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=f"s3://{BUCKET}", help="s3://bucket[/prefix] or local dir with frames/ and metadata/")
    p.add_argument("--dest", required=True, help="s3://bucket/prefix or local directory for the index")
    p.add_argument("--profile", help="AWS profile (default: environment / instance profile)")
    p.add_argument("--size", type=int, default=256, help="frames/<size>px to index")
    p.add_argument("--min-frames", type=int, default=10, help="drop camera views with fewer video frames")
    p.add_argument("--max-frames", type=int, default=300, help="drop camera views with more video frames")
    p.add_argument("--val-frac", type=float, default=0.1, help="fraction of official train held out for validation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-kcal-per-g", type=float, default=9.0, help="flag labels above this energy density")
    p.add_argument("--max-mass", type=float, default=3000.0, help="flag labels above this mass (g)")
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()

    dishes, views, stats, report = build(
        Source(args.src, args.profile), f"frames/{args.size}px", args.min_frames, args.max_frames,
        args.val_frac, args.seed, args.max_kcal_per_g, args.max_mass, args.workers,
    )
    if args.dest.startswith("s3://") and args.profile:
        import boto3

        boto3.setup_default_session(profile_name=args.profile)
    sink = Sink(args.dest)
    sink.put_bytes("dishes.csv", to_csv(dishes))
    sink.put_bytes("views.csv", to_csv(views))
    sink.put_bytes("label_stats.json", json.dumps(stats, indent=2).encode())
    sink.put_bytes("report.json", json.dumps(report, indent=2).encode())
    print(json.dumps({k: v for k, v in report.items() if k not in ("dropped", "flagged")}, indent=2))
    print(f"{len(report['flagged'])} dishes flagged label_ok=0; see report.json")
    if report["no_manifest"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
