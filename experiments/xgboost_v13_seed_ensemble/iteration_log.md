# xgboost_v13_seed_ensemble Iteration Log

Append-only. One block per canonical CV run. See the bundled `plugins/model-family-mae/references/reflection_protocol.md`.

Required metadata per entry: stage, change_kind, hypothesis_unit, feature_group, anchor_run_id, change_from_previous, hypothesis, observation, comparison, significance, attribution, next_hypothesis.

## 20260519-223357-smoke-v7_full_seed_bag_3

- stage: smoke
- feature_lane: v7_full_seed_bag_3
- change_kind: feature
- hypothesis_unit: seed_bagging_variance_reduction
- feature_group: ensemble
- anchor_run_id: n/a
- status: keep
- cv_mae: 47863.11289815094
- cv_mae_std: 4850.754539245637
- runtime_seconds: 3846.681366899982
- change_from_previous: smoke_lane_a_seed_bag_3
- hypothesis: xgboost_v13_seed_ensemble smoke lane A (NEW family): 3-seed bagged v7-full average. For each outer fold, fit v7-FULL (global + top-15 per-type sub-models, n_est=8000, lr=0.05, all v7 hyperparams) on outer-train at THREE random_state values (42, 2026, 1234) and average the expm1 predictions equally. Pure variance reduction mechanism -- same recipe, different random subsamples (subsample=0.8 + colsample_bytree=0.6 + sub-model row partitions). Bias unchanged; errors partially decorrelated by random seed. Anchor: v7 promoted seed=42 46308.02 +/- 5754.24. v7 2-seed mean (seeds 42+2026) 46770.55. Hypothesis: 3-seed average lifts -300 to -800 vs v7 seed=42 in typical cases (partial error correlation between seeds); best-case (independent errors) ~-2400 lift; worst-case (perfectly correlated) tied. Expected runtime ~51 min (3 v7 fits per outer fold, each ~3.4 min, * 5 outer folds = 51 min for 5-fold CV).
- observation: cv_mae 47863.11 +/- 4850.75 at 3846.7s (~64 min, longer than projected 51 min). cv_mae_std 4851 -- slightly tighter than v7 (5754) but only a 16% reduction.
- comparison: vs v7 anchor (46308.02 +/- 5754.24), delta_mae = +1555.10 (regression). vs v7 2-seed mean (46770.55), delta = +1092.56 (regression). The 3-seed bag is meaningfully WORSE than even the 2-seed mean.
- significance: pooled_std (vs v7) = sqrt((4850.75^2 + 5754.24^2)/2) = 5325.83; band = 1331.46. |delta_mae| = 1555.10 > band -> regression (significant, ~1.17 bands deep).
- attribution: one-knob work item (bagging mechanism added on top of v7-full). All three v7 instances are identical recipe; only random_state differs across {42, 2026, 1234}. Verified.
- next_hypothesis: initial diagnosis was Jensen-inequality upward-bias from averaging expm1 (price-scale) predictions on a heavy-tailed target. Lane B tests log-space averaging (expm1(mean(log_pred))) which removes the Jensen bias term proportional to noise variance. If lane B beats lane A by a noise-aware margin, Jensen was the issue and bagging mechanism IS viable. If lane B ties lane A, the issue is correlated errors and bagging cannot reduce v7's MAE further.

## 20260519-234034-smoke-v7_full_seed_bag_3_logspace

- stage: smoke
- feature_lane: v7_full_seed_bag_3_logspace
- change_kind: preprocessing
- hypothesis_unit: seed_bagging_variance_reduction
- feature_group: ensemble
- anchor_run_id: 20260519-223357-smoke-v7_full_seed_bag_3
- status: keep
- cv_mae: 48029.75757169427
- cv_mae_std: 4927.41929570721
- runtime_seconds: 3737.6702467000578
- change_from_previous: smoke_lane_b_seed_bag_3_logspace
- hypothesis: xgboost_v13_seed_ensemble smoke lane B: single knob vs lane A = AVERAGING SPACE. Lane A averaged expm1 (price-scale) predictions across 3 seeds and regressed +1555 vs v7 due to Jensen-inequality upward-bias on heavy-tailed log-normal noise. Lane B averages log1p (training space) predictions across the same 3 seeds {42, 2026, 1234} then applies expm1 ONCE at the end. Mathematically the correct bagging for log-trained models. Bias term proportional to noise variance is eliminated. Expected: lift -300 to -800 vs v7 seed=42 in typical case (partial error correlation); best case -2400 (independent errors); worst case tied. Compare to v7 promoted 46308.02 +/- 5754.24 and lane A 47863.11 +/- 4850.75. Expected runtime ~64 min (same compute as lane A: 3 v7 fits per outer fold).
- observation: cv_mae 48029.76 +/- 4927.42 at 3737.7s (~62 min). cv_mae_std 4927 -- nearly identical to lane A's 4851. Per-fold MAE: 47956, 40666, 56086, 48738, etc. Same spread shape as lane A.
- comparison: vs v7 anchor (46308.02), delta = +1721.74 (regression). vs lane A (47863.11 +/- 4850.75), delta = +166.65 (slight regression direction). The log-space averaging was actually slightly WORSE than price-space averaging.
- significance: pooled_std (vs lane A) = sqrt((4927.42^2 + 4850.75^2)/2) = 4889.31; band = 1222.33. |delta_mae| = 166.65 << band -> tie_within_noise. Lane A and lane B are tied. vs v7: pooled_std = 5368.78; band = 1342.20; |delta_mae| = 1721.74 > band -> regression (significant, ~1.28 bands).
- attribution: one-knob work item (averaging space: expm1-then-mean vs mean-of-log-then-expm1). Verified.
- next_hypothesis: lane A and lane B tied within noise => the Jensen-bias hypothesis is FALSE for this dataset/model. The real issue is CORRELATED ERRORS across v7 random_states: XGB's stochasticity (subsample=0.8 + colsample_bytree=0.6) provides too little decorrelation when model bias dominates the noise. Bagging cannot reduce v7's MAE because the per-seed errors are not independent. PARK xgboost_v13_seed_ensemble. To beat v7 you need a fundamentally different recipe with uncorrelated errors -- something neither HGB (blend_v2 result) nor v7-variants (this result) provides. Untried in this session: ExtraTrees with abs_error, quantile boosting, mixed-recipe bagging (different hyperparams + different seeds).
