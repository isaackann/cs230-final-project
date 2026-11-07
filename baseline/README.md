# multi-view resnet-50 baseline

baseline for our cs230 project. it predicts calories, protein, carbs and fat
directly from a few frames of a dish.

## what it does

- imagenet pretrained resnet-50, same weights for every frame
- average the frame features (padded frames are masked out)
- small mlp head gives 4 numbers
- targets are always in this order: calories (kcal), protein (g), carbs (g), fat (g)
- adam, l1 loss on standardized targets (mean and std from isaac's label_stats.json)
- freeze modes: frozen (head only), layer4 (head + last resnet block), full (everything)

## files

- config.py has the settings and the target order
- model.py is the model and the freeze modes
- data.py connects the datasets to the training code
- train.py trains one run
- sweep.py runs a few runs in a row (freeze, lr, bs_wd, backbone_lr)
- evaluate.py scores a checkpoint
- logger.py and summarize_runs.py write tensorboard logs, a csv and plots
- test_model_synthetic.py checks the model with fake tensors (no data needed)
- infra/launch_training.py starts a gpu instance on aws (dry run unless you pass --launch)

## setup

    pip install -r requirements.txt

you also need
- a local copy of the bucket (index/v1, metadata/metadata, frames/256px)
- isaac's repo cloned, since data.py uses training/dataset.py from it

## how to test it

1. check the model with fake tensors, no data needed

       python3 test_model_synthetic.py

   it checks output shapes for 1, 2 and 4 views, which weights are trainable in each
   freeze mode, that gradients flow, and that the loss goes down on a tiny batch.
   it should end with "all phase 1 tests passed".

2. try a short real run (about 1.5 min per epoch on a laptop with layer4)

       python3 train.py --data isaac --isaac_root <bucket copy> --isaac_repo <isaac repo> \
           --freeze_mode layer4 --epochs 1 --batch_size 16 --num_workers 4 --run_name quick_test

   the first lines print the number of dishes (3523 train, 394 val), the target mean and std
   and the views per dish in the first batch. val calorie MAE after 1 epoch should be somewhere
   around 75 to 85 kcal.

3. score a checkpoint

       python3 evaluate.py --ckpt runs/quick_test/best.pt --split val \
           --isaac_root <bucket copy> --isaac_repo <isaac repo>

   this writes runs/quick_test/eval_val/ with metrics.json, mae_vs_views.csv and plots
   (error vs number of views, predicted vs true). use val while tuning and only use
   --split test for final numbers.

reference run, layer4, 15 epochs, batch 16, lr 1e-4, seed 0, val split:
calories 50.6 kcal, protein 5.1 g, carbs 5.1 g, fat 3.2 g (val loss 0.283, best epoch 13).
results can differ a little on other hardware.

## how to run experiments

    # one run
    python3 train.py --data isaac --isaac_root <bucket copy> --isaac_repo <isaac repo> \
        --freeze_mode layer4 --epochs 15 --batch_size 16 --run_name my_run

    # a sweep (freeze, lr, bs_wd or backbone_lr). add --dry_run to just print the runs
    python3 sweep.py --name freeze --data isaac --isaac_root <bucket copy> --isaac_repo <isaac repo> --epochs 15

    # compare all runs, makes runs/all_runs_summary.csv, curves.png and best_mae.png
    python3 summarize_runs.py --runs_dir runs
    tensorboard --logdir runs

every field in config.py is also a command line flag. each run gets its own folder in runs/
with config.json, history.csv (one row per epoch), summary.json, best.pt and last.pt.
finished runs are skipped when you rerun a sweep, so it can be restarted.

## notes for comparing models

- use the same splits, frames per dish, optimizer and number of epochs
- train draws 1 to 4 random frames per dish, val and test use fixed seeded frames
- test results are reported on all dishes and without the dishes that have a twin in train
- pick settings on val and only look at test once at the end
