# main model: multi-view ingredient attention

predicts which ingredients are in a dish and how many grams of each, then gets calories,
protein, carbs and fat from the per-gram nutrient table. the baseline (../baseline) instead
predicts the 4 numbers directly.

## model

- same resnet-50 as the baseline (imagenet weights, layer4 fine-tuned by default)
- each frame becomes a 512-d token (`--token_mode view`), or each 7x7 grid cell of each frame
  does (`--token_mode spatial`)
- one learned query per ingredient attends over the dish's tokens (8-head cross-attention,
  padded frames masked out)
- per ingredient k: presence p_k (sigmoid) and grams if present r_k (softplus)
- expected grams m_k = p_k * r_k, nutrients = sum_k m_k * per_gram[k] (fixed table)
- only ingredients seen in train are modeled (208 of 555 with `--min_ingr_count 1`)
- presence starts at each ingredient's train frequency, grams at its average amount

loss = bce(presence, pos_weight) + lambda_mass * L1(grams, present items only) / mass_scale
       + lambda_nutr * L1(nutrients) / train std
       + lambda_absent * (grams put on ingredients not in the dish) / mass_scale   (off by default)

the last term exists because, without it, ~200 absent ingredients each get a small p and
together supply most of the predicted calories. val `phantom_kcal` tracks those calories.

hybrid head (`--hybrid true`): nutrients = lookup + a small correction predicted directly from
the dish's average token (like the baseline head). the correction starts at 0 and
`--lambda_corr` (default 0.1) adds lambda_corr * |correction| / train std to the loss, so the
lookup does most of the work. val `lookup_val_loss` scores the lookup alone and `corr_kcal`
is the average calorie correction per dish, which shows how much each part contributes.

two-stage training: `--nutr_start_epoch N` turns the nutrient loss off before epoch N, so
early epochs train presence and grams only (1 = on from the start, the default).

the nutrient term uses the same scaling as the baseline loss, and `val_loss` is defined the
same way for both models, so the two compare directly.

## files

    config.py                every setting, each is also a flag
    data.py                  shared dataset (../training/dataset.py) + ingredient targets and stats
    model.py                 backbone + ingredient attention + presence/mass heads
    losses.py                the 3-part loss and val metrics
    train.py                 training loop
    evaluate.py              scores a checkpoint with 1-4 views (same outputs as the baseline)
    logger.py                runs/<run_name>/ files, same format as the baseline
    test_model_synthetic.py  checks with fake tensors

## run it

run everything from inside this folder (it has its own config.py, model.py, train.py).

    # checks with fake tensors, no data needed (should end with "all main model tests passed")
    python3 test_model_synthetic.py

    # 1 epoch on real data
    python3 train.py --isaac_root <bucket copy> --epochs 1 --batch_size 16 --num_workers 4 \
        --run_name main_smoke

    # full run
    python3 train.py --isaac_root <bucket copy> --epochs 15 --batch_size 16 --num_workers 4 \
        --lr_schedule cosine --run_name main_run

    # score it (use --split test only for final numbers)
    python3 evaluate.py --ckpt runs/main_run/best.pt --split val --isaac_root <bucket copy>

## compare with the baseline

train both with the same settings (views, epochs, batch size, lr schedule) and the same
`--out_root`, then from ../baseline:

    python3 summarize_runs.py --runs_dir <out_root>

history.csv has the baseline's columns plus train_bce, train_mass, train_nutr, train_corr,
presence_f1, ingr_mass_mae (grams error on ingredients that are really there), dish_mass_mae,
phantom_kcal, lookup_val_loss and corr_kcal.
