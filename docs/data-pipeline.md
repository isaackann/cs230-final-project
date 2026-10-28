# Data pipeline

Turns the Nutrition5k side-angle videos into small, square RGB frames in our
S3 bucket for training.

## Source data

Nutrition5k is a public Google Cloud Storage bucket, readable anonymously over HTTPS:

```
https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/
  imagery/side_angles/<dish_id>/camera_{A,B,C,D}.h264   ~20-45 MB each
  metadata/dish_metadata_cafe{1,2}.csv                  per-dish nutrients + ingredients
  metadata/ingredients_metadata.csv                     per-gram nutrients by ingredient
  dish_ids/dish_ids_all.txt                             5,006 dish ids
  dish_ids/splits/{rgb,depth}_{train,test}_ids.txt      official splits
```

Things to know about the videos:

- They are raw H.264 streams (no container), 1920×1080, roughly 140-300 frames each.
  The four cameras look at the plate from different sides while it sweeps through the frame.
- **Not every dish has all four cameras.** For example, `dish_1556572657` has only C and D,
  and the public bucket returns 404 for the missing ones. Each dish's manifest records which
  cameras exist.
- **213 dishes have no side-angle video at all.** Their manifests have an empty `cameras`
  object; drop them when building side-angle train/test lists.
- A few source videos exist but are **0-byte files** (e.g. `dish_1560368815/camera_D.h264`).
  These are skipped and listed under `empty_cameras` in the manifest.
- Some streams log harmless `error while decoding MB` warnings from ffmpeg. The frames still decode.

## Frame extraction (`pipeline/extract_frames.py`)

For each dish and each available camera:

1. Download the `.h264` video to a temporary directory.
2. Count its frames (stream copy, no decode).
3. Pick **4 frames per camera**, one at the center of each quarter of the
   video, so they cover the sweep without using the very first or last frame.
4. Scale the short side to 256 px and center-crop to **256×256** JPEG (quality `-q:v 2`, ~12 KB each).
5. Upload to `frames/256px/<dish_id>/camera_X_fNNNNN.jpg`, where `NNNNN` is the frame index in the video.
6. Write `manifest.json` last. It holds the frame counts, the chosen indices, file names,
   sizes and timings. If the manifest exists, the dish is done, so reruns skip it and can resume.

Why 256 px instead of 224: it leaves room for random-crop augmentation down to
the ResNet-50 input size of 224. Evaluation uses a center crop to 224.

A 1080×1080 center crop of a 1920×1080 frame keeps the plate in view for the
dishes checked so far. Spot-check more dishes after the full run.

### Running it

Locally (needs ffmpeg on PATH, or `pip install imageio-ffmpeg`):

```bash
pip install -r requirements.txt
python pipeline/extract_frames.py --dest ./out --limit 2
```

On EC2 (uses the `cs230` AWS profile; the instance terminates itself when done):

```bash
python infra/launch_extraction.py --limit 10                 # test run
python infra/launch_extraction.py --instance-type c7i.2xlarge --workers 8 --max-minutes 240   # full run
```

Copy the metadata CSVs and splits into the bucket (one time):

```bash
python pipeline/extract_frames.py --copy-metadata s3://cs230-nutrition5k-859867728284-us-east-2-an/metadata
```

## How training should use the frames

The frames in storage are a pool. The model sees a random subset per example:

- **N ≤ 4 frames per example**, a random count from 1 to 4.
- Draw them from **one or two neighboring cameras** (A-B, B-C, C-D, D-A), to look
  like what a wearable camera would see when glancing at a plate from one side.
- Keep all frames of a dish in the same split (use the official `rgb_*_ids.txt` splits).
- Evaluate with 1, 2 and 4 frames to plot error against the number of views.

## Test runs

| Run               | Where                        | Dishes | Result                                                          |
| ----------------- | ---------------------------- | ------ | --------------------------------------------------------------- |
| 2026-10-27        | Laptop (M-series, 2 workers) | 2      | ~8 s per dish including download; 24 frames, ~12.5 KB per frame |
| `20261027-213126` | EC2 `c7i.large`, 2 workers   | 10     | All failed: Ubuntu's ffmpeg 6.1 prints no `frame=` count for stream copies. Fixed by counting packets with `-f framecrc`. |
| `20261027-215500` | EC2 `c7i.large`, 2 workers   | 10     | All 10 done, all 4 cameras each. 66.8 s wall (6.7 s/dish), 160 frames, 2.1 MB of JPEGs from 798 MB of video. |
| `20261027-215710` | EC2 `c7i.2xlarge`, 8 workers | 4,996  | **Full run.** 4,995 done, 10 skipped (test), 1 failed (0-byte camera D video). 80 min wall; 73,768 frames, 1.09 GB from 191 GB of video; 1,871 harmless decode warnings. |
| 2026-10-28 retry  | Laptop, 1 worker             | 1      | `dish_1560368815` redone after skipping empty videos: cameras A, B, C. |

### Final dataset (`frames/256px/`)

- 5,006 manifests (every dish), 73,940 frames, 1.10 GB.
- Cameras per dish: 4,273 have all 4, 353 have 3, 167 have 2, 0 have 1, 213 have none
  (4,793 dishes usable). Dishes per camera: A 4,332, B 4,762, C 4,617, D 4,774.
- Only one empty source video: `dish_1560368815` camera D.

### Full-run estimate (from `20261027-215500`)

- **Time:** ~5,000 dishes × 6.7 s ≈ 9.3 h on `c7i.large`, or ≈ 2.3 h on `c7i.2xlarge` with 8 workers (if it scales linearly with vCPUs).
- **Compute cost:** ≈ $0.85 either way (`c7i.large` $0.089/h, `c7i.2xlarge` $0.357/h).
- **S3:** ~85,000 PUT requests ≈ $0.43 one time; ~1 GB stored ≈ $0.03/month.
- **Total:** about **$1.30** to extract the whole dataset.
