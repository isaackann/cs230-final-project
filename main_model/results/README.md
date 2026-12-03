# main model results (val split)

all numbers are on the **val** split (394 dishes, 4 views). no test numbers yet: test is run
once, on the final models.

    val_summary.csv     best epoch of every run: val loss, nutrient MAEs, ingredient metrics
    val_curves.png      val loss and calorie MAE per epoch, 200-epoch baseline vs main model
    run_files/<run>/    config.json, history.csv (every epoch), summary.json for each run

## shared settings

every run: resnet-50 with layer4 fine-tuned (except main_spatial_full_30ep), adam lr 1e-4,
weight decay 1e-4, batch 16, cosine lr schedule, 1-4 random training views, seed 0. runs
differ only in what the name says.

| run | val loss | cal (kcal) | protein (g) | carbs (g) | fat (g) |
|---|---|---|---|---|---|
| baseline_cos_15ep | 0.248 | 47.3 | 4.3 | 4.2 | 3.0 |
| baseline_cos_30ep | 0.227 | 44.0 | 3.9 | 3.8 | 2.8 |
| baseline_cos_50ep | 0.209 | 41.3 | 3.5 | 3.5 | 2.5 |
| baseline_cos_100ep | 0.196 | 39.1 | 3.3 | 3.2 | 2.4 |
| **baseline_cos_200ep** | 0.185 | 36.8 | 3.1 | 3.1 | 2.2 |
| main_view_15ep | 0.374 | 54.5 | 6.2 | 8.0 | 4.4 |
| main_view_pw2_15ep | 0.391 | 54.4 | 6.4 | 8.7 | 4.6 |
| main_view_pw2_abs0.3_15ep | 0.499 | 84.3 | 11.3 | 8.9 | 4.5 |
| main_spatial_15ep | 0.304 | 51.2 | 5.5 | 5.4 | 3.7 |
| main_spatial_30ep | 0.272 | 46.5 | 5.2 | 4.5 | 3.4 |
| main_spatial_2stage_30ep | 0.319 | 53.1 | 5.6 | 5.9 | 3.9 |
| main_spatial_full_30ep | 0.300 | 50.8 | 5.5 | 5.3 | 3.6 |
| main_spatial_50ep | 0.238 | 40.4 | 4.5 | 4.1 | 2.9 |
| main_spatial_full_50ep | 0.269 | 46.9 | 5.0 | 4.7 | 3.1 |
| main_spatial_100ep | 0.214 | 38.6 | 3.9 | 3.7 | 2.6 |
| **main_spatial_200ep** | **0.184** | **35.9** | 3.1 | 3.1 | 2.2 |
| main_spatial_hybrid_30ep | 0.252 | 46.6 | 4.4 | 4.1 | 3.3 |
| main_spatial_hybrid_lc0.3_30ep | 0.267 | 46.6 | 4.9 | 4.6 | 3.2 |
| main_spatial_hybrid_50ep | 0.231 | 43.2 | 4.2 | 3.8 | 2.8 |

ingredient metrics for the main model runs:

| run | presence F1 | grams error (g) | phantom kcal | lookup-only val loss | correction (kcal) |
|---|---|---|---|---|---|
| main_spatial_30ep | 0.350 | 11.4 | 161 | = val loss | - |
| main_spatial_50ep | 0.378 | 10.7 | 146 | = val loss | - |
| main_spatial_100ep | 0.458 | 9.6 | 122 | = val loss | - |
| main_spatial_200ep | 0.548 | 7.9 | 82 | = val loss | - |
| main_spatial_full_30ep | 0.348 | 12.0 | 156 | = val loss | - |
| main_spatial_full_50ep | 0.364 | 11.2 | 154 | = val loss | - |
| main_spatial_hybrid_30ep | 0.347 | 11.9 | 186 | 0.349 | 19 |
| main_spatial_hybrid_lc0.3_30ep | 0.349 | 11.5 | 164 | 0.276 | 0.2 |
| main_spatial_hybrid_50ep | 0.373 | 11.0 | 170 | 0.293 | 14 |

phantom kcal: predicted calories per dish from ingredients that are not in the dish.
correction: average size of the hybrid head's calorie correction per dish.

## findings

- **training length matters most, and more for the main model.** val loss gap between the
  main model and the baseline at the same length:

  | epochs | baseline | main | gap |
  |---|---|---|---|
  | 30 | 0.227 | 0.272 | 0.045 |
  | 50 | 0.209 | 0.238 | 0.029 |
  | 100 | 0.196 | 0.214 | 0.018 |
  | 200 | 0.185 | 0.184 | -0.001 |

  from 100 to 200 epochs the main model gained 0.030 and the baseline 0.011. both are now
  levelling off (best epoch 174 for the main model, 190 for the baseline). the flat last
  epochs of each 30/50 run came from the cosine lr reaching ~0, not from the model being done
- **at 200 epochs the main model is on par with the baseline**: val loss 0.184 vs 0.185,
  calories 35.9 vs 36.8 kcal, protein 3.10 vs 3.13 g, carbs 3.11 vs 3.14 g, fat 2.22 vs
  2.17 g. every difference is within single-seed noise, so the fair claim is "same accuracy
  as the baseline, plus the ingredient list and grams that the baseline cannot give"
- spatial tokens (7x7 grid per frame) beat view tokens (one averaged vector per frame) by a
  wide margin, carbs most of all
- **recognition improves slowly with training.** presence F1 sat at ~0.35 through 30 epochs
  in every setup, then rose to 0.378 at 50, 0.458 at 100 and 0.548 at 200 epochs, while
  phantom calories fell (161, 146, 122, 82 kcal) and the grams error fell (11.4, 10.7, 9.6,
  7.9 g). so the early F1 plateau was too little training, not a hard limit. changing the loss and fine-tuning more
  of the resnet did not speed this up:
  - lowering pos_weight and penalizing grams on absent ingredients did not help
  - two-stage training (presence and mass only for epochs 1-10, nutrient loss from epoch 11)
    did not raise F1 in stage 1, and the model went back to blending once the nutrient loss
    was on. caveat: stage 1 used pos_weight 10, which inflates presence, so stage 1 totals
    were far too high
  - fine-tuning the whole resnet (backbone lr 1e-5) trailed layer4 by the same margin at 30
    epochs (0.300 vs 0.272) and at 50 epochs (0.269 vs 0.238), with lower F1. train loss was
    also higher, so this is slower learning, not overfitting. caveat: the 0.1 lr multiplier
    also slowed layer4, which trains at 1e-4 in the other runs
- **hybrid head** (nutrients = ingredient lookup + a small direct correction, L1 penalty
  lambda_corr on the correction): with lambda_corr 0.1 it lowers val loss (0.272 to 0.252 at
  30 epochs, 0.238 to 0.231 at 50), mostly on protein, carbs and fat. the correction is small
  (14-19 kcal per dish) but the lookup alone gets worse (0.293 at 50 epochs vs 0.238 without
  the head): the two parts lean on each other. with lambda_corr 0.3 the correction shuts off
  (0.2 kcal) and the run matches the plain main model, so the penalty acts as an on/off switch
  rather than a smooth trade-off
- single seed: differences under ~0.02 val loss are within run-to-run noise

## final models (for the test split)

- baseline: baseline_cos_200ep
- main model: main_spatial_200ep (lookup only, fully interpretable)

the hybrid head was only run up to 50 epochs (0.231 vs 0.238 without it at 50), so it is
reported as a val-only ablation.

the baseline runs here use cosine and batch 16. the team's earlier baseline results in
../../baseline/results use a fixed lr.
