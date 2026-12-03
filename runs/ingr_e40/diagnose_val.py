"""Validation-only ingredient interventions; run from the repository root."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "model"))
from data import ManifestViews, manifest_collate
from evaluate import load_ingredient
from metrics import nutrient_metrics
from train import get_device, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", action="store_true", help="Reuse this checkpoint's saved validation predictions")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run = Path(__file__).resolve().parent
    ckpt = run / "best.pt"
    device = get_device()
    model, vocab = load_ingredient(str(ckpt), str(REPO / "data"), device)
    ds = ManifestViews(str(REPO / "data"), "val", k=4)
    loader = DataLoader(ds, batch_size=8, num_workers=0, shuffle=False,
                        collate_fn=manifest_collate)
    print(f"device={device}; validation dishes={len(ds)}; views=4", flush=True)
    out = run / "diagnostic_val"
    if args.cached:
        previous = json.loads((out / "metrics.json").read_text())
        assert previous["checkpoint_sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
        assert previous["manifest_sha256"] == hashlib.sha256((REPO / "model/manifests/val.json").read_bytes()).hexdigest()
        res = torch.load(out / "predictions.pt", map_location="cpu", weights_only=False)
    else:
        res = predict(model, loader, vocab, device)
    p, r, y, g = (res[k] for k in ("p", "r", "present", "grams"))
    variants = {
        "current_p_times_r": p * r,
        "remove_absent_mass_only": y * p * r,
        "true_presence_times_predicted_r": y * r,
        "predicted_p_times_true_grams": p * g,
        "true_grams_lookup_oracle": g,
    }
    out.mkdir(exist_ok=True)
    torch.save(res, out / "predictions.pt")
    summary = {
        "checkpoint": str(ckpt.relative_to(REPO)),
        "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256((REPO / "model/manifests/val.json").read_bytes()).hexdigest(),
        "split": "val", "views": 4, "n_dishes": len(ds), "device": str(device),
        "variants": {},
    }
    per_dish = []
    for name, m in variants.items():
        nutrients = m @ vocab.per_gram
        err = m - g
        pos = y.bool()
        row = nutrient_metrics(nutrients, res["totals"])
        row.update({
            "mass_abs_err_per_dish_g": err.abs().sum(1).mean().item(),
            "mass_mae_present_g": err[pos].abs().mean().item(),
            "leakage_g_per_dish": (m * ~pos).sum(1).mean().item(),
            "leakage_kcal_per_dish": ((m * ~pos) @ vocab.per_gram[:, 0]).mean().item(),
            "sum_mass_mae_g": (m.sum(1) - res["totals"][:, 1]).abs().mean().item(),
        })
        summary["variants"][name] = row
        print(name, json.dumps(row), flush=True)
        for i, dish_id in enumerate(res["dish_ids"]):
            per_dish.append({"variant": name, "dish_id": dish_id,
                             "true_calories": res["totals"][i, 0].item(),
                             "predicted_calories": nutrients[i, 0].item(),
                             "calories_error": (nutrients[i, 0] - res["totals"][i, 0]).item(),
                             "mass_abs_err_g": err[i].abs().sum().item(),
                             "leakage_g": (m[i] * ~pos[i]).sum().item()})
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out / "per_dish.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_dish[0]))
        writer.writeheader()
        writer.writerows(per_dish)


if __name__ == "__main__":
    main()
