# CS230 final project: nutrition estimation from multi-view food images

> **Note:** `main` only has the data pipeline. The model work is on branches:
>
> - `isaac/main-model`: the final ingredient model (`model/`), its runs (`runs/`), and the results in the final report
> - `jiapei/main-model`: another version of the ingredient-attention model (`main_model/`)
> - `baseline`: the direct-regression ResNet-50 baseline (`baseline/`)

A multi-task model (shared ResNet-50 encoder, ingredient attention over views,
ingredient classification and mass regression heads) trained on
[Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) to
estimate calories and macronutrients from a few frames of a meal. Takes a
wearables-first perspective via multiple first-person POVs.

## Files

```
pipeline/extract_frames.py        video -> 256px frames, local or S3
pipeline/build_index.py           manifests + labels + splits -> index CSVs and label stats
training/dataset.py               multi-view PyTorch dataset with targets for the baseline and ingredient model
infra/launch_extraction.py        runs the extraction on a self-terminating EC2 instance
infra/extraction_user_data.sh     boot script for that instance
docs/aws-setup.md                 AWS project, cost controls, quotas, S3, IAM
docs/data-pipeline.md             dataset layout, extraction details, sampling plan
```

## Quick start

```bash
pip install -r requirements.txt
python pipeline/extract_frames.py --dest ./out --limit 2     # try it locally
aws login --profile cs230                                     # AWS access, if needed
python infra/launch_extraction.py --limit 10                  # run on EC2
```

## Dataset

Notes

- Some dishes don't have all four cameras (e.g. `dish_1556572657` only has C and D). The manifest records which cameras each dish has, so the data loader will need to handle dishes with fewer views.
- Images are stored as 256 x 256 so that we can perform random-crop augmentation down to 224 x 224 for ResNet-50
