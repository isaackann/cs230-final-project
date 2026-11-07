# multi-view resnet-50 baseline

predicts calories, protein, carbs and fat directly from a few frames of a dish.

## model

- imagenet pretrained resnet-50, same weights for every frame
- average the frame features (padded frames are masked out)
- small mlp head gives 4 numbers, in this order: calories (kcal), protein (g), carbs (g), fat (g)
- adam, l1 loss on standardized targets
- freeze modes: frozen (head only), layer4 (head + last resnet block), full (everything)

## setup

    pip install -r requirements.txt

you need a local copy of the dataset bucket (index/v1, metadata/metadata, frames/256px)
and the dataset repo cloned, since data.py uses its training/dataset.py.
the flags --isaac_root and --isaac_repo point at those two folders.

## test it

    # model checks with fake tensors, no data needed (should end with "all phase 1 tests passed")
    python3 test_model_synthetic.py

    # short real run, about 1.5 min per epoch with layer4
    python3 train.py --data isaac --isaac_root <bucket copy> --isaac_repo <repo> \
        --freeze_mode layer4 --epochs 1 --batch_size 16 --num_workers 4 --run_name quick_test

    # score the checkpoint (use --split test only for final numbers)
    python3 evaluate.py --ckpt runs/quick_test/best.pt --split val \
        --isaac_root <bucket copy> --isaac_repo <repo>

reference run (layer4, 15 epochs, batch 16, lr 1e-4, seed 0, val split):
calories 50.6 kcal, protein 5.1 g, carbs 5.1 g, fat 3.2 g. can differ a little on other hardware.

## run experiments

    python3 train.py --data isaac --isaac_root <bucket copy> --isaac_repo <repo> \
        --freeze_mode layer4 --epochs 15 --run_name my_run

    # sweeps: freeze, lr, bs_wd, backbone_lr (--dry_run to just print the runs)
    python3 sweep.py --name freeze --data isaac --isaac_root <bucket copy> --isaac_repo <repo> --epochs 15

    # compare runs: writes runs/all_runs_summary.csv and plots
    python3 summarize_runs.py --runs_dir runs
    tensorboard --logdir runs

results/ has the plots and table from the freeze comparison (val split, 15 epochs each).

every field in config.py is a flag. each run gets runs/<run_name>/ with config.json,
history.csv, summary.json, best.pt and last.pt. finished runs are skipped when a sweep is rerun.
