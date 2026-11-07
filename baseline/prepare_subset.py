# downloads a small subset of nutrition5k, 4 frames per dish (one per side camera A-D)
# center crop + resize to 224
# videos are ~20MB each so we only get the first 1MB (range request), thats ~14 frames
# this is just for dev, not the same as isaacs real pipeline
# no imports from the project so it can run with python3 -I
#   python3 -I prepare_subset.py --out_dir data/subset --n_pool 80 --n_test 20
import argparse
import csv
import os
import random
import subprocess
import tempfile
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import imageio_ffmpeg

BASE = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
CAMERAS = ["A", "B", "C", "D"]
PREFIX_BYTES = 1_000_000
FRAME_IDX = 8           # skip the first few frames, just in case
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def fetch(url, out_path, byte_range=None):
    req = urllib.request.Request(url)
    if byte_range is not None:
        req.add_header("Range", "bytes=0-" + str(byte_range))
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    with open(out_path, "wb") as f:
        f.write(data)


def get_frame(dish_id, cam, frames_dir):
    # returns True if we got a frame
    url = BASE + "/imagery/side_angles/" + dish_id + "/camera_" + cam + ".h264"
    out_jpg = os.path.join(frames_dir, dish_id, "camera_" + cam + ".jpg")
    if os.path.exists(out_jpg):
        return True
    os.makedirs(os.path.dirname(out_jpg), exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        vid = os.path.join(tmp, "v.h264")
        try:
            fetch(url, vid, byte_range=PREFIX_BYTES)
        except Exception as e:
            print("  download failed", dish_id, cam, e)
            return False

        # try the chosen frame first then fall back to frame 0
        for idx in [FRAME_IDX, 0]:
            vf = "select=eq(n\\," + str(idx) + "),crop='min(iw,ih)':'min(iw,ih)',scale=224:224"
            cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "h264", "-i", vid,
                   "-vf", vf, "-frames:v", "1", "-q:v", "2", "-y", out_jpg]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(out_jpg) and os.path.getsize(out_jpg) > 0:
                return True
    return False


def get_dish(dish_id, frames_dir):
    ok = True
    for cam in CAMERAS:
        if not get_frame(dish_id, cam, frames_dir):
            ok = False
            break
    if not ok:
        # clean up half done dishes so we dont load them later
        d = os.path.join(frames_dir, dish_id)
        if os.path.isdir(d):
            for fn in os.listdir(d):
                os.remove(os.path.join(d, fn))
            os.rmdir(d)
    return dish_id, ok


def read_labels(meta_paths):
    # csv columns are: dish_id, total_calories, total_mass, total_fat, total_carb, total_protein, ...
    # our order is calories, protein, carbs, fat
    labels = {}
    for path in meta_paths:
        with open(path) as f:
            for row in csv.reader(f):
                if len(row) < 6:
                    continue
                dish_id = row[0]
                cal = float(row[1])
                fat = float(row[3])
                carb = float(row[4])
                protein = float(row[5])
                labels[dish_id] = [cal, protein, carb, fat]
    return labels


def read_ids(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def make_groups(dish_ids, gap_s=600):
    # dish ids are unix timestamps. scans close in time are probably the same meal
    # being built up, so keep them together when splitting train/val
    ids = sorted(dish_ids, key=lambda d: int(d.split("_")[1]))
    groups = []
    for d in ids:
        t = int(d.split("_")[1])
        if len(groups) > 0 and t - groups[-1][1] <= gap_s:
            groups[-1][0].append(d)
            groups[-1][1] = t
        else:
            groups.append([[d], t])
    return [g[0] for g in groups]


def download_many(candidates, n_wanted, frames_dir, workers):
    # keep going in chunks until we have enough dishes that worked
    good = []
    i = 0
    while len(good) < n_wanted and i < len(candidates):
        need = n_wanted - len(good)
        chunk = candidates[i:i + need]
        i += need
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda d: get_dish(d, frames_dir), chunk))
        for dish_id, ok in results:
            if ok:
                good.append(dish_id)
        print("  have", len(good), "of", n_wanted)
    return good


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="data/subset")
    parser.add_argument("--n_pool", type=int, default=240)   # train + val dishes
    parser.add_argument("--n_test", type=int, default=60)
    parser.add_argument("--val_frac", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    meta_dir = os.path.join(args.out_dir, "meta")
    frames_dir = os.path.join(args.out_dir, "frames")
    os.makedirs(meta_dir, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)

    # metadata + official split files
    files = {
        "dish_metadata_cafe1.csv": BASE + "/metadata/dish_metadata_cafe1.csv",
        "dish_metadata_cafe2.csv": BASE + "/metadata/dish_metadata_cafe2.csv",
        "rgb_train_ids.txt": BASE + "/dish_ids/splits/rgb_train_ids.txt",
        "rgb_test_ids.txt": BASE + "/dish_ids/splits/rgb_test_ids.txt",
    }
    for name, url in files.items():
        p = os.path.join(meta_dir, name)
        if not os.path.exists(p):
            print("downloading", name)
            fetch(url, p)

    labels = read_labels([os.path.join(meta_dir, "dish_metadata_cafe1.csv"),
                          os.path.join(meta_dir, "dish_metadata_cafe2.csv")])
    train_ids = [d for d in read_ids(os.path.join(meta_dir, "rgb_train_ids.txt")) if d in labels]
    test_ids = [d for d in read_ids(os.path.join(meta_dir, "rgb_test_ids.txt")) if d in labels]
    print("official train", len(train_ids), "official test", len(test_ids))

    rng = random.Random(args.seed)
    rng.shuffle(train_ids)
    rng.shuffle(test_ids)

    print("downloading train/val pool")
    pool = download_many(train_ids, args.n_pool, frames_dir, args.workers)
    print("downloading test")
    test = download_many(test_ids, args.n_test, frames_dir, args.workers)

    # dish level split, whole groups go to val
    groups = make_groups(pool)
    rng.shuffle(groups)
    n_val_target = int(len(pool) * args.val_frac)
    val = []
    train = []
    for g in groups:
        if len(val) < n_val_target:
            val += g
        else:
            train += g

    # sanity: no dish in two splits
    assert len(set(train) & set(val)) == 0
    assert len(set(train + val) & set(test)) == 0

    rows = []
    for split, ids in [("train", train), ("val", val), ("test", test)]:
        for d in ids:
            rows.append([d, split] + labels[d])

    label_path = os.path.join(args.out_dir, "labels.csv")
    with open(label_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dish_id", "split", "calories", "protein", "carbs", "fat"])
        w.writerows(rows)

    print("wrote", label_path)
    print("train", len(train), "val", len(val), "test", len(test))


if __name__ == "__main__":
    main()
