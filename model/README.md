# ingredient model

Predicts which ingredients are on the plate and how many grams of each from 1-4 frames, then
computes calories, fat, carbs and protein with the Nutrition5k per-gram table.

## model

- resnet-50 up to layer4 (7x7 map) on the real frames only; the tokens of all frames form one set
- ImageNet-pretrained ResNet-50 is fully fine-tuned by default at LR 1e-5; new layers train at LR 1e-4
- `--freeze_mode` supports `full`, `layer4`, or `frozen`; backbone LR is `--lr * --backbone_lr_mult` (default 0.1)
- 208 ingredient queries (every ingredient seen in train) cross-attend jointly to those tokens
- presence head gives p_k, mass head gives r_k grams; gated mass m_k = p_k r_k
- nutrients = m @ per_gram (fixed). exact on val labels given true grams (see oracle.py)
- losses: asymmetric loss on presence (summed over ingredients), log-gram L1 on present
  ingredients only, z-scored L1 on the 4 nutrients, total mass (aux head), and sum of m_k vs mass
- presence and mass biases start at train prevalence and median grams

## files

    oracle.py      lookup oracles (full vs collapsed vocabulary) and the fixed eval frame manifests
    manifests/     val.json, test.json: 4 ordered frames per dish, alternating cameras; k frames = first k
    net.py         the model
    losses.py      vocabulary + losses
    data.py        manifest dataset for evaluation (training uses training/dataset.py directly)
    metrics.py     nutrient, presence, calibration and leakage metrics
    train.py       training; history.csv / summary.json in the same format as baseline/
    evaluate.py    k = 1, 2, 4 frames, subsets, val-tuned threshold, correction curves; can rescore a baseline ckpt
    test_net.py    checks on fake tensors (masking, invariance, freezing, losses, corrections)

## run

    .venv/bin/python model/test_net.py                                  # "all ingredient model tests passed"
    .venv/bin/python model/oracle.py --root data                        # oracle table
    .venv/bin/python model/train.py --run_name smoke --limit 32 --epochs 2 --pretrained false
    .venv/bin/python model/train.py --run_name ingr_full --epochs 15
    .venv/bin/python model/evaluate.py --ckpt runs/ingr_full/best.pt --split val      # also tunes tau
    .venv/bin/python model/evaluate.py --baseline_ckpt <baseline best.pt> --split val   # same frames as above
    .venv/bin/python model/evaluate.py --ckpt runs/ingr_full/best.pt --split test     # final numbers only

Overfit check: `--limit 32 --epochs 40 --dropout 0 --lr 3e-4 --val_on_train true` should
reach presence F1 above 0.95 on those dishes (0.975 and 26 kcal on 2026-11-25).

Train once with the shared `train_transform`. Wearable degradation is a separate experiment that has to be
applied to the baseline as well.
