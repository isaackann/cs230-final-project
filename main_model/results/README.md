# main model results (val split)

all numbers are on the **val** split (394 dishes, 4 views). no test numbers yet: test is run
once, on the final models.

    val_summary.csv     best epoch of every run: val loss, nutrient MAEs, ingredient metrics
    val_curves.png      val loss and calorie MAE per epoch, baseline vs main model
    run_files/<run>/    config.json, history.csv (every epoch), summary.json for each run

## shared settings

every run: resnet-50 with layer4 fine-tuned (except main_spatial_full_30ep), adam lr 1e-4, weight decay 1e-4, batch 16,
cosine lr schedule, 1-4 random training views, seed 0. runs differ only in what the name says.

| run | val loss | cal (kcal) | protein (g) | carbs (g) | fat (g) |
|---|---|---|---|---|---|
| baseline_cos_15ep | 0.248 | 47.3 | 4.3 | 4.2 | 3.0 |
| baseline_cos_30ep | **0.227** | **44.0** | **3.9** | **3.8** | **2.8** |
| main_view_15ep | 0.374 | 54.5 | 6.2 | 8.0 | 4.4 |
| main_view_pw2_15ep | 0.391 | 54.4 | 6.4 | 8.7 | 4.6 |
| main_view_pw2_abs0.3_15ep | 0.499 | 84.3 | 11.3 | 8.9 | 4.5 |
| main_spatial_15ep | 0.304 | 51.2 | 5.5 | 5.4 | 3.7 |
| main_spatial_30ep | 0.272 | 46.5 | 5.2 | 4.5 | 3.4 |
| main_spatial_2stage_30ep | 0.319 | 53.1 | 5.6 | 5.9 | 3.9 |
| main_spatial_full_30ep | 0.300 | 50.8 | 5.5 | 5.3 | 3.6 |

- spatial tokens (7x7 grid per frame) beat view tokens (one averaged vector per frame) by a
  wide margin, carbs most of all
- lowering pos_weight and penalizing grams on absent ingredients did not help
- two-stage training (presence and mass only for epochs 1-10, nutrient loss from epoch 11)
  did not help either. presence F1 plateaued at ~0.35 in stage 1, the same as one-stage
  training, and the model went back to blending once the nutrient loss was on. so the limit
  is recognition (features, data per ingredient), not the loss balance. caveat: stage 1 used
  pos_weight 10, which inflates presence, so stage 1 totals were far too high
- fine-tuning the whole resnet (backbone lr 1e-5) did not help either: presence F1 stayed
  at 0.35 and val loss was worse (0.300 vs 0.272). train loss was also higher, so this is
  slower learning, not overfitting. caveat: the 0.1 lr multiplier also slowed layer4, which
  trains at 1e-4 in the other runs. with the two-stage result, this points to too little
  data per ingredient as the limit on recognition, not the features
- both models improve from 15 to 30 epochs and peak around epoch 28
- the main model still trails the baseline, most on protein and fat
- single seed: differences under ~0.02 val loss are within run-to-run noise

the baseline runs here use cosine and batch 16. the team's earlier baseline results in
../../baseline/results use a fixed lr.
