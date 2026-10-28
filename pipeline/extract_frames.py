"""Extract evenly spaced RGB frames from Nutrition5k side-angle videos.

For each dish, downloads camera_{A,B,C,D}.h264 from the public Nutrition5k
bucket, picks `--frames-per-camera` frames spaced evenly through each sweep,
center-crops and resizes them to `--size` px squares, and writes them to
`--dest` (an s3:// prefix or a local directory):

    <dest>/<dish_id>/camera_A_f00123.jpg
    <dest>/<dish_id>/manifest.json      # written last; marks the dish done

Dishes whose manifest already exists are skipped, so reruns resume.

Examples:
    python extract_frames.py --dest ./out --limit 1
    python extract_frames.py --dest s3://BUCKET/frames/256px --limit 10 --workers 2
    python extract_frames.py --copy-metadata s3://BUCKET/metadata
"""

import argparse
import concurrent.futures as cf
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

N5K_URL = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
N5K_LIST_URL = "https://storage.googleapis.com/storage/v1/b/nutrition5k_dataset/o"
CAMERAS = "ABCD"


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # pip fallback when no system ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def download(url, dest):
    """Download url to dest. Returns False on 404 (some dishes lack cameras)."""
    try:
        with urllib.request.urlopen(url, timeout=300) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        return True
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


class Sink:
    """Writes files to an s3://bucket/prefix or a local directory."""

    def __init__(self, dest):
        self.is_s3 = dest.startswith("s3://")
        if self.is_s3:
            import boto3

            bucket, _, prefix = dest[5:].partition("/")
            self.bucket, self.prefix = bucket, prefix.strip("/")
            self.s3 = boto3.client("s3")
        else:
            self.root = Path(dest)

    def _key(self, rel):
        return f"{self.prefix}/{rel}" if self.prefix else rel

    def exists(self, rel):
        if not self.is_s3:
            return (self.root / rel).exists()
        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._key(rel))
            return True
        except self.s3.exceptions.ClientError as e:
            if e.response["Error"]["Code"] in ("404", "NoSuchKey"):
                return False
            raise

    def put_file(self, rel, path):
        if self.is_s3:
            self.s3.upload_file(str(path), self.bucket, self._key(rel))
        else:
            out = self.root / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out)

    def put_bytes(self, rel, data):
        if self.is_s3:
            self.s3.put_object(Bucket=self.bucket, Key=self._key(rel), Body=data)
        else:
            out = self.root / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)


def count_frames(ff, video):
    # Raw .h264 has no container index, so list packets with a stream copy
    # (framecrc prints one line per packet; works across ffmpeg versions).
    out = subprocess.run(
        [ff, "-hide_banner", "-loglevel", "error", "-i", str(video),
         "-map", "0:v:0", "-c", "copy", "-f", "framecrc", "-"],
        capture_output=True, text=True, check=True,
    ).stdout
    n = sum(1 for line in out.splitlines() if line and not line.startswith("#"))
    if n == 0:
        raise RuntimeError(f"no frames found in {video}")
    return n


def pick_indices(n_frames, k):
    """Centers of k equal segments, so frames span the sweep without hitting the ends."""
    return sorted({int((i + 0.5) * n_frames / k) for i in range(min(k, n_frames))})


def extract(ff, video, indices, size, out_dir, camera):
    select = "+".join(f"eq(n\\,{i})" for i in indices)
    vf = (
        f"select='{select}',"
        f"scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}"
    )
    pattern = out_dir / f"tmp_{camera}_%03d.jpg"
    subprocess.run(
        [ff, "-hide_banner", "-loglevel", "error", "-i", str(video), "-vf", vf,
         "-fps_mode", "passthrough", "-q:v", "2", str(pattern)],
        check=True,
    )
    outputs = sorted(out_dir.glob(f"tmp_{camera}_*.jpg"))
    if len(outputs) != len(indices):
        raise RuntimeError(f"camera {camera}: expected {len(indices)} frames, got {len(outputs)}")
    named = []
    for idx, path in zip(indices, outputs):
        final = out_dir / f"camera_{camera}_f{idx:05d}.jpg"
        path.rename(final)
        named.append(final)
    return named


def process_dish(dish_id, sink, ff, k, size):
    if sink.exists(f"{dish_id}/manifest.json"):
        return {"dish_id": dish_id, "skipped": True}
    t0 = time.time()
    manifest = {"dish_id": dish_id, "size": size, "frames_per_camera": k, "cameras": {}}
    timing = {"download_s": 0.0, "extract_s": 0.0, "upload_s": 0.0}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for cam in CAMERAS:
            video = tmp / f"camera_{cam}.h264"
            t = time.time()
            ok = download(f"{N5K_URL}/imagery/side_angles/{dish_id}/camera_{cam}.h264", video)
            timing["download_s"] += time.time() - t
            if not ok:
                continue
            if video.stat().st_size == 0:  # a few source videos are empty files
                manifest.setdefault("empty_cameras", []).append(cam)
                video.unlink()
                continue
            t = time.time()
            n = count_frames(ff, video)
            indices = pick_indices(n, k)
            frames = extract(ff, video, indices, size, tmp, cam)
            timing["extract_s"] += time.time() - t
            t = time.time()
            for f in frames:
                sink.put_file(f"{dish_id}/{f.name}", f)
            timing["upload_s"] += time.time() - t
            manifest["cameras"][cam] = {
                "video_bytes": video.stat().st_size,
                "n_frames": n,
                "frame_indices": indices,
                "files": [f.name for f in frames],
                "jpeg_bytes": sum(f.stat().st_size for f in frames),
            }
            video.unlink()
    manifest["timing"] = {k_: round(v, 2) for k_, v in timing.items()}
    manifest["timing"]["total_s"] = round(time.time() - t0, 2)
    sink.put_bytes(f"{dish_id}/manifest.json", json.dumps(manifest, indent=2).encode())
    return manifest


def copy_metadata(dest):
    """Mirror Nutrition5k metadata/ and dish_ids/ (CSVs, splits) into dest."""
    sink = Sink(dest)
    for prefix in ("metadata/", "dish_ids/"):
        url = f"{N5K_LIST_URL}?prefix=nutrition5k_dataset/{prefix}&fields=items(name)"
        with urllib.request.urlopen(url, timeout=60) as r:
            names = [o["name"] for o in json.load(r).get("items", [])]
        for name in names:
            rel = name.removeprefix("nutrition5k_dataset/")
            with urllib.request.urlopen(f"{N5K_URL}/{rel}", timeout=300) as r:
                sink.put_bytes(rel, r.read())
            print(f"copied {rel}")


def load_dish_ids(path):
    if path:
        text = Path(path).read_text()
    else:
        with urllib.request.urlopen(f"{N5K_URL}/dish_ids/dish_ids_all.txt", timeout=60) as r:
            text = r.read().decode()
    return [line.strip() for line in text.splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", help="s3://bucket/prefix or local directory for frames")
    p.add_argument("--dish-ids", help="file with one dish id per line (default: all 5,006 dishes)")
    p.add_argument("--start", type=int, default=0, help="index of first dish to process")
    p.add_argument("--limit", type=int, help="max number of dishes to process")
    p.add_argument("--frames-per-camera", type=int, default=4)
    p.add_argument("--size", type=int, default=256, help="output square size in px")
    p.add_argument("--workers", type=int, default=2, help="dishes processed in parallel")
    p.add_argument("--summary", help="also write the run summary JSON here (s3://bucket/key or local path)")
    p.add_argument("--copy-metadata", metavar="DEST", help="copy metadata CSVs and splits to DEST, then exit")
    args = p.parse_args()

    if args.copy_metadata:
        copy_metadata(args.copy_metadata)
        return
    if not args.dest:
        p.error("--dest is required")

    ff = ffmpeg_exe()
    sink = Sink(args.dest)
    dish_ids = load_dish_ids(args.dish_ids)[args.start:]
    if args.limit:
        dish_ids = dish_ids[: args.limit]

    t0 = time.time()
    results, failures = [], []
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(process_dish, d, sink, ff, args.frames_per_camera, args.size): d for d in dish_ids}
        for fut in cf.as_completed(futures):
            dish = futures[fut]
            try:
                r = fut.result()
            except Exception as e:  # keep going; failed dishes are listed in the summary
                failures.append({"dish_id": dish, "error": repr(e)[:500]})
                print(f"FAIL {dish}: {e!r}", file=sys.stderr, flush=True)
                continue
            results.append(r)
            if r.get("skipped"):
                print(f"skip {dish}", flush=True)
            else:
                cams = "".join(r["cameras"])
                print(f"done {dish} cameras={cams} {r['timing']['total_s']}s", flush=True)

    done = [r for r in results if not r.get("skipped")]
    summary = {
        "dishes_requested": len(dish_ids),
        "dishes_done": len(done),
        "dishes_skipped": len(results) - len(done),
        "dishes_failed": len(failures),
        "failures": failures,
        "wall_s": round(time.time() - t0, 1),
        "workers": args.workers,
        "frames_written": sum(len(c["files"]) for r in done for c in r["cameras"].values()),
        "jpeg_bytes": sum(c["jpeg_bytes"] for r in done for c in r["cameras"].values()),
        "video_bytes": sum(c["video_bytes"] for r in done for c in r["cameras"].values()),
        "camera_counts": {cam: sum(cam in r["cameras"] for r in done) for cam in CAMERAS},
    }
    if done:
        summary["mean_dish_s"] = round(sum(r["timing"]["total_s"] for r in done) / len(done), 1)
    print(json.dumps(summary, indent=2))
    if args.summary:
        parent, _, name = args.summary.rpartition("/")
        Sink(parent or ".").put_bytes(name, json.dumps(summary, indent=2).encode())
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
