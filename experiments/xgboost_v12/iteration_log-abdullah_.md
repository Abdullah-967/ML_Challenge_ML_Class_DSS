# xgboost_v12 Iteration Log

Append-only. One block per canonical CV run. See the bundled `plugins/model-family-mae/references/reflection_protocol.md`.

Required metadata per entry: stage, change_kind, hypothesis_unit, feature_group, anchor_run_id, change_from_previous, hypothesis, observation, comparison, significance, attribution, next_hypothesis.

## 20260515-222325-smoke-v7_anchor_per_type_depth

- stage: smoke
- feature_lane: v7_anchor_per_type_depth
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260509-192702-deepen-v6_capacity_path
- status: keep
- cv_mae: 46301.57199703391
- cv_mae_std: 5744.594547872888
- runtime_seconds: 1050.5611045999976
- change_from_previous: smoke_lane_a_per_type_depth_top2
- hypothesis: v12 smoke lane A (pure-XGB architecture probe at v7 anchor): single knob = per-type sub-model max_depth heterogeneity. v7 promoted (2-seed mean 46770.55) and v8 tune confirmed every global hyperparameter axis (lr, max_depth, mcw, subsample, colsample, reg_lambda) is saturated at the v7 anchor. Untested axis: each per-type sub-model currently inherits depth=6 identically. Hypothesis: the two highest-volume property types (UNE MAISON 10085 records ~37%, UN APPARTEMENT 6443 ~24%) have enough samples to support a deeper tree (depth=7) than the long-tail sparse types. Recipe: keep global model + 13 sparse-type sub-models at depth=6 (= v7 anchor); flip top-2 sub-models to depth=7. All other hyperparameters (n_est=8000, lr=0.05, mcw=5, subsample=0.8, colsample=0.6) and the feature set are identical to v7. Compare cv_mae to v7 anchor 46308.02 +/- 5754.24 (seed=42).
- observation: cv_mae 46301.57 +/- 5744.59 at 1050.6s. Runtime 30% faster than v7's full-capacity 1505s for the same arch (machine variance — first two launches timed out at 600s/2400s; third launch completed cleanly). Fold mean essentially indistinguishable from v7 anchor.
- comparison: vs v7 anchor 20260509-192702 (46308.02 +/- 5754.24), delta_mae = -6.45 (tied). Projected 2-seed mean (if seed=2026 matches v7's 47233.08): 46767.32, vs v7 promoted 46770.55 -- effectively identical. vs v6 confirmed 46922.95: delta -621. No path to "by far" beating v7 from this knob alone.
- significance: pooled_std = sqrt((5744.59^2 + 5754.24^2)/2) = 5749.42; noise_band = 0.25 * pooled_std = 1437.35. |delta_mae| = 6.45 << noise_band -> tie_within_noise. Per-type depth=7 for top-2 volume types neither helps nor hurts. v7's uniform depth=6 is not architecturally underspecified for high-volume types.
- attribution: one-knob work item; only DEEP_SUBMODEL_TYPES depth changed; verified.
- next_hypothesis: complete smoke triad before any deepen decision. Lane B = reg:pseudohubererror objective swap (loss function axis); Lane C = capacity_pair lr=0.025 + n_est=16000 (capacity push axis). If both also land within noise, the architectural plateau established by v8/v9/v10/v11 is confirmed for v12 anchor too -- promote v7 stays. If one lifts (delta <= -noise_band), deepen along that axis.

## 20260516-060210-smoke-v7_anchor_squarederror_objective

- stage: smoke
- feature_lane: v7_anchor_squarederror_objective
- change_kind: hyperparameter
- hypothesis_unit: objective_change_squarederror
- feature_group: n_a
- anchor_run_id: 20260509-192702-deepen-v6_capacity_path
- status: discard
- cv_mae: 235479685.18953
- cv_mae_std: 454438612.88874906
- runtime_seconds: 698.2211665999785
- change_from_previous: smoke_lane_b_squarederror
- hypothesis: v12 smoke lane B revised (pure-XGB loss function probe at v7 anchor): single knob = swap objective from reg:absoluteerror to reg:squarederror. Original pseudo-Huber probe crashed at predict-time (huber_slope=1.0 mismatched log1p residual scale ~0.1-0.5, gradients vanished, predictions diverged). reg:squarederror is the canonical L2 default, a clean single-knob swap from v7's L1, well-behaved on log1p target. Tests whether L2 weighting (heavier penalty on large residuals) helps or hurts MAE relative to L1 at v7 architecture. Compare cv_mae to v7 anchor 46308.02 +/- 5754.24 (seed=42).
- observation: catastrophic prediction divergence on 2 of 5 folds. fold_0_mae 1.14B, fold_1_mae 32.3M, fold_2_mae 50.5k (clean), fold_3_mae 962k, fold_4_mae 56.7k (clean). cv_mae 235M +/- 454M -- meaningless aggregate. Runtime 698s (faster than L1 anchor; squarederror gradient computation is cheaper but the model overfits to extreme outliers).
- comparison: vs v7 anchor 46308.02, delta_mae = +235M -- not measurable in noise units, this is a catastrophic regression. The two pre-pivot runs (pseudo-Huber default, lane B v1) and this run (squarederror) both fail at v7 capacity (n_est=8000) on log1p target. Conclusion: the objective axis is incompatible with v7's high-capacity recipe on log1p target -- L1 (absoluteerror) is load-bearing.
- significance: pooled_std unusable when one side has near-infinite variance. Treat as ruled-out regression; objective change axis is documented dead.
- attribution: one-knob work item; only objective swapped (with associated huber_slope or none); verified.
- next_hypothesis: objective axis ruled out at v7 anchor. The original lane B (pseudo-Huber) and this revised lane B (squarederror) both fail on log1p + n_est=8000. Documented as a discarded axis. Move to lane C (capacity_pair lr=0.025 + n_est=16000) to complete smoke triad. If lane C also ties within noise, the v12 pivot has confirmed that pure-XGB axes are exhausted on the v7 anchor (consistent with v8/v11 plateau finding); recommendation will be park v12 and either confirm v7 remains champion or take a different direction.

## 20260516-061533-smoke-v7_anchor_capacity_pair_lr025_n16k

- stage: smoke
- feature_lane: v7_anchor_capacity_pair_lr025_n16k
- change_kind: capacity_pair
- hypothesis_unit: capacity_pair_lr_halved
- feature_group: n_a
- anchor_run_id: 20260509-192702-deepen-v6_capacity_path
- status: discard
- cv_mae: 48164.23813252253
- cv_mae_std: 5002.057418483956
- runtime_seconds: 2093.3960565000016
- change_from_previous: smoke_lane_c_capacity_pair
- hypothesis: v12 smoke lane C (pure-XGB capacity probe at v7 anchor): mechanically-paired single knob = pair lr 0.05->0.025 with n_est 8000->16000. Total step budget preserved; slower learning explores a smoother loss surface. v6->v7 lifted -152 mean from n_est 6000->8000 alone at fixed lr. v8 iter1 tested lr=0.03 alone (no capacity bump) and regressed; the canonical paired knob has never been tested at v7 anchor. Expected runtime ~2x lane A (1050s) -> ~2100s = 35 min. Compare cv_mae to v7 anchor 46308.02 +/- 5754.24 (seed=42).
- observation: cv_mae 48164.24 +/- 5002.06 at 2093.4s (exactly 2x lane A runtime as predicted; n_est doubled, lr halved, mechanically paired). cv_mae_std notably tighter (5002 vs anchor 5754) but mean materially worse. No prediction divergence -- model converges cleanly, just to a worse optimum.
- comparison: vs v7 anchor 20260509-192702 (46308.02 +/- 5754.24), delta_mae = +1856.22 (regression). vs lane A 46301.57 (family best so far), delta = +1862.67. vs v6 confirmed 46922.95, delta = +1241. Direction of the capacity axis at v7 anchor: NEGATIVE for paired (lr/2, n*2). v8 iter1 (lr=0.03 alone) had also regressed at fixed n_est. Capacity axis exhausted at v7 anchor in both directions.
- significance: pooled_std = sqrt((5002.06^2 + 5754.24^2)/2) = 5391.31; noise_band = 0.25 * pooled_std = 1347.83. |delta_mae| = 1856.22 > noise_band -> regression (significant). Pair (lr=0.025, n_est=16000) is meaningfully worse than v7's (lr=0.05, n_est=8000).
- attribution: one knob (mechanically paired lr+n_est); only those two values changed; verified.
- next_hypothesis: smoke triad complete (3/3, one keep + two discards). Family best = lane A (per-type depth heterogeneity) at 46301.57, tied within noise vs v7 anchor 46308.02. Pure-XGB scouting of three orthogonal axes (per-type architecture, objective, capacity_pair) confirms the v7 plateau is robust: only the heterogeneity axis is non-destructive, and even there the lift is null. Advance to deepen along lane A (heterogeneity) but with realistic expectations -- the v8/v9/v10/v11 plateau pattern is now strongly supported. Deepen iter1 candidates: (1) extend depth=7 to top-3 types (add "TERRAIN DE TYPE TERRE ET PRE"); (2) try depth=8 for top-2 instead of 7; (3) per-type lr heterogeneity (lr=0.04 for high-volume, 0.05 for sparse). Pick iter1 = (1) extend coverage as the smallest single-knob extension of the kept lane.

## 20260516-065259-deepen-v7_anchor_per_type_depth_top3

- stage: deepen
- feature_lane: v7_anchor_per_type_depth_top3
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260515-222325-smoke-v7_anchor_per_type_depth
- status: keep
- cv_mae: 46311.74194876633
- cv_mae_std: 5735.672131240055
- runtime_seconds: 1065.6700431999925
- change_from_previous: deepen_iter1_per_type_depth_top3
- hypothesis: v12 deepen iter1 (extend lane A heterogeneity): single knob = grow DEEP_SUBMODEL_TYPES from top-2 (UNE MAISON, UN APPARTEMENT) to top-3 (add TERRAIN DE TYPE TERRE ET PRE, 2020 records ~7% of train). All other settings identical to lane A. Tests whether expanding deep-tree coverage to the third-most-common type lifts MAE beyond lane A's tie (46301.57 vs v7 46308.02). Anchor for comparison: lane A 20260515-222325 (46301.57 +/- 5744.59).
- observation: cv_mae 46311.74 +/- 5735.67 at 1065.7s (identical runtime to lane A: 1051s; the 3rd sub-model at depth=7 has 2020 records so the extra cost is marginal). Fold mean indistinguishable from both lane A and v7 anchor.
- comparison: vs lane A 46301.57 (family best), delta_mae = +10.17. vs v7 anchor 46308.02, delta_mae = +3.72. Projected 2-seed mean (if seed=2026 ~ v7's 47233): 46772.37 -- still effectively v7 (46770.55).
- significance: pooled_std (vs lane A) = sqrt((5735.67^2 + 5744.59^2)/2) = 5740.13; noise_band = 0.25 * 5740.13 = 1435.03. |delta_mae| = 10.17 << 1435 -> tie_within_noise. The 3rd type's contribution to depth heterogeneity is exactly zero. Two consecutive heterogeneity tests (lane A top-2, this iter top-3) both null.
- attribution: one-knob work item; only DEEP_SUBMODEL_TYPES tuple changed (added "TERRAIN DE TYPE TERRE ET PRE"); verified.
- next_hypothesis: heterogeneity-by-coverage is tapped out (top-2 vs top-3 both tie). Try heterogeneity-by-depth-magnitude next: iter2 = depth=8 for top-2 types (instead of depth=7) at lane A's coverage. If iter2 also ties, try heterogeneity-on-a-different-knob: iter3 = per-type lr (top-2 use lr=0.04). Each is one knob from the prior anchor.

## 20260516-071209-deepen-v7_anchor_per_type_depth8_top2

- stage: deepen
- feature_lane: v7_anchor_per_type_depth8_top2
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260515-222325-smoke-v7_anchor_per_type_depth
- status: keep
- cv_mae: 46301.07451844971
- cv_mae_std: 5745.050722077995
- runtime_seconds: 2654.829696800007
- change_from_previous: deepen_iter2_per_type_depth8_top2
- hypothesis: v12 deepen iter2 (heterogeneity-by-depth-magnitude): single knob = increase top-2 sub-model max_depth from 7 (lane A) to 8. Same coverage as lane A (UNE MAISON + UN APPARTEMENT only). Iter1 broadened coverage to top-3 with depth=7 (tied at 46311.74); this iter goes deeper instead of broader. Tests whether depth=8 in the two highest-volume types extracts more signal. Anchor for comparison: lane A 20260515-222325 (46301.57 +/- 5744.59); v7 anchor 46308.02.
- observation: cv_mae 46301.07 +/- 5745.05 at 2654.8s (2.5x lane A runtime; depth 6->8 ~doubles tree complexity for 2 of 16 sub-models, plus deeper trees in the eval branch). Fold mean essentially identical to lane A.
- comparison: vs lane A 46301.57 (prior family best), delta_mae = -0.50 (literally indistinguishable -- under fold rounding noise). vs v7 anchor 46308.02, delta_mae = -6.95. vs iter1 46311.74, delta = -10.67. Per-type depth axis is FLAT: depth=7-top-2, depth=7-top-3, depth=8-top-2 all within 11 MAE of each other.
- significance: pooled_std (vs lane A) = sqrt((5745.05^2 + 5744.59^2)/2) = 5744.82; noise_band = 0.25 * 5744.82 = 1436.21. |delta_mae| = 0.50 << 1436 -> tie_within_noise. Now updated as new family best on tie-with-simpler-runtime ranking, but the lift is zero. Doubling sub-model depth for top-2 types extracts no signal.
- attribution: one-knob work item; only DEEP_SUBMODEL_DEPTH constant changed (7 -> 8); verified.
- next_hypothesis: v7 plateau is now strongly confirmed for v12 too -- five tests scouted (lane A tie, lane B catastrophic regression, lane C significant regression, iter1 tie, iter2 tie). The per-type depth heterogeneity axis is flat in all three variants tested. No single-knob pure-XGB lever has lifted MAE meaningfully. Continuing 8 more deepen iters at ~20-40 min each will burn ~3-5 hours of compute on axes (per-type lr, per-type n_est, per-type blend, top_k=17, gamma split penalty, monotone_constraints, DART) that have NO theoretical reason to lift more than the depth/coverage axis just tested. This is informative for the user's "by far beat v7" target -- which is structurally not reachable via pure-XGB on the v7 anchor.

## 20260516-080957-deepen-v7_anchor_per_type_blend

- stage: deepen
- feature_lane: v7_anchor_per_type_blend
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260515-222325-smoke-v7_anchor_per_type_depth
- status: keep
- cv_mae: 46292.75109458881
- cv_mae_std: 5730.97219799399
- runtime_seconds: 2354.6830971000018
- change_from_previous: deepen_iter3_per_type_blend
- hypothesis: v12 deepen iter3 (heterogeneity-by-blend-weight): single knob vs lane A = per-type BLEND weight. Top-2 volume types (UNE MAISON, UN APPARTEMENT) use blend=0.5 (specialized sub-model weighted more heavily); the other 13 sub-models keep blend=0.3 (v7 default). Depth=7 for top-2 (matching lane A; reverts iter2's depth=8 to keep single-knob discipline). Tests whether weighting the high-volume specialized sub-models more heavily extracts signal that depth heterogeneity alone did not.
- observation: cv_mae 46292.75 +/- 5730.97 at 2354.7s. Folds: 44693.55, 41111.30, 40642.08, 56087.27, 48929.55 -- spread similar to anchor. Runtime 2.2x lane A (depth=7 same, but recomputation overhead and possibly different background load); session was interrupted before reflect, recovered post-completion from result.json.
- comparison: vs lane A 46301.57 (prior family best), delta_mae = -8.82. vs v7 anchor 46308.02, delta_mae = -15.27. vs iter2 46301.07, delta_mae = -8.32. Projected 2-seed mean (if seed=2026 ~ v7's 47233): 46762.91 -- still effectively v7 (46770.55). Smallest "best v12" yet, but direction is positive.
- significance: pooled_std (vs lane A) = sqrt((5730.97^2 + 5744.59^2)/2) = 5737.78; noise_band = 0.25 * 5737.78 = 1434.45. |delta_mae| = 8.82 << 1434 -> tie_within_noise. The per-type BLEND=0.5 lift is real but not noise-aware significant. Best heterogeneity axis tested so far.
- attribution: one-knob work item; only HIGH_BLEND_WEIGHT/HIGH_BLEND_TYPES added; verified.
- next_hypothesis: positive direction on the BLEND axis -- push further. Iter4 = BLEND=0.7 for top-2 (more aggressive). If iter4 also lifts in the same direction (cumulative -16+ MAE), it's still tied but trending; if it flips back toward anchor, BLEND=0.5 is the local optimum. Either way, stay one knob away from the family-best anchor (iter3) for clean attribution.

## 20260518-164057-deepen-v7_anchor_per_type_blend07

- stage: deepen
- feature_lane: v7_anchor_per_type_blend07
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260516-080957-deepen-v7_anchor_per_type_blend
- status: keep
- cv_mae: 46362.877878953164
- cv_mae_std: 5719.987537571819
- runtime_seconds: 2329.065415000019
- change_from_previous: deepen_iter4_per_type_blend07
- hypothesis: v12 deepen iter4 (push BLEND axis): single knob vs iter3 = HIGH_BLEND_WEIGHT 0.5 -> 0.7 for top-2 types (UNE MAISON, UN APPARTEMENT). Iter3 lifted -8.82 vs lane A on BLEND=0.5 -- direction is positive but tied within noise. Push further to test if BLEND axis has more signal. If iter4 lifts cumulatively, BLEND direction is real; if it tips back, 0.5 was the local optimum. Other settings: depth=7 for top-2 (matches iter3), all other v7 hyperparams intact. Compare to iter3 family best 46292.75 +/- 5730.97.
- observation: cv_mae 46362.88 +/- 5719.99 at 2329.1s. cv_mae_std tighter than iter3 (5720 vs 5731) but fold mean tipped back upward.
- comparison: vs iter3 (family best, BLEND=0.5) 46292.75, delta_mae = +70.13 (regression direction). vs lane A 46301.57, delta = +61.31. vs v7 anchor 46308.02, delta = +54.86. The BLEND axis has a local minimum near 0.5 -- pushing to 0.7 hurts. iter3 likely sits at or near the per-type BLEND optimum.
- significance: pooled_std (vs iter3) = sqrt((5719.99^2 + 5730.97^2)/2) = 5725.48; noise_band = 0.25 * 5725.48 = 1431.37. |delta_mae| = 70.13 << 1431 -> tie_within_noise (regression direction). Still officially a tie, but the trend reversal confirms BLEND=0.5 was a local optimum, not the start of a slope.
- attribution: one-knob work item; only HIGH_BLEND_WEIGHT changed (0.5 -> 0.7); verified.
- next_hypothesis: BLEND axis has a local optimum near 0.5; pushing past it (to 0.7) tips back. To confirm 0.5 is the local minimum (not just smaller than 0.7), iter5 = BLEND=0.4 (between v7's 0.3 and iter3's 0.5). If iter5 is intermediate (between iter3 and lane A), 0.5 is the local sweet spot. If iter5 lifts further (< iter3), 0.4 might be the better local value. Either way, after iter5 the BLEND axis is mapped and we move to a different heterogeneity dimension (per-type lr or per-type mcw).

## 20260518-172139-deepen-v7_anchor_per_type_blend04

- stage: deepen
- feature_lane: v7_anchor_per_type_blend04
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260516-080957-deepen-v7_anchor_per_type_blend
- status: keep
- cv_mae: 46287.60283552319
- cv_mae_std: 5737.582869686332
- runtime_seconds: 2034.6587807000033
- change_from_previous: deepen_iter5_per_type_blend04
- hypothesis: v12 deepen iter5 (BLEND local minimum probe): single knob vs iter3 family best = HIGH_BLEND_WEIGHT 0.5 -> 0.4. Iter3 (BLEND=0.5) lifted -8.82 vs lane A, iter4 (BLEND=0.7) regressed +70.13 vs iter3. The BLEND axis has a local optimum near 0.5. This iter probes BLEND=0.4 to confirm 0.5 is the local min (iter5 should land between iter3 and lane A) or find a better value (iter5 < iter3). After iter5 the BLEND axis is mapped at 3 points and the next dimension can be tested.
- observation: cv_mae 46287.60 +/- 5737.58 at 2034.7s. New family best (1st re-launch after kill; result clean). BLEND axis now mapped at 4 points: 0.3=46308.02 (v7), 0.4=46287.60 (this), 0.5=46292.75 (iter3), 0.7=46362.88 (iter4) -- shallow U with minimum near 0.4.
- comparison: vs iter3 (prior family best) 46292.75, delta_mae = -5.15. vs lane A 46301.57, delta = -13.97. vs v7 anchor 46308.02, delta = -20.42. Projected 2-seed mean (if seed=2026 ~ v7's 47233): 46760.34 -- improving but still effectively v7 (46770.55) within projected noise.
- significance: pooled_std (vs iter3) = sqrt((5737.58^2 + 5730.97^2)/2) = 5734.28; noise_band = 0.25 * 5734.28 = 1433.57. |delta_mae| = 5.15 << 1433 -> tie_within_noise. New family best by absolute MAE but still not a noise-aware improvement -- standard within-noise drift.
- attribution: one-knob work item; only HIGH_BLEND_WEIGHT changed (0.5 -> 0.4); verified.
- next_hypothesis: BLEND axis mapped, local optimum near 0.4 confirmed. Next dimension: per-type lr heterogeneity. Iter6 = lr=0.04 for top-2 types (others 0.05). Single knob from iter5 anchor. v8 tune confirmed global lr is saturated at 0.05; per-type lr is untested. If iter6 also lifts, the heterogeneity hypothesis (high-volume types want slightly different hyperparams than long-tail) gets stronger evidence; if it ties or regresses, the BLEND axis is the only lifter.

## 20260518-201230-deepen-v7_anchor_per_type_lr04

- stage: deepen
- feature_lane: v7_anchor_per_type_lr04
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260518-172139-deepen-v7_anchor_per_type_blend04
- status: keep
- cv_mae: 46277.64458914931
- cv_mae_std: 5731.055338641586
- runtime_seconds: 1781.5589577000355
- change_from_previous: deepen_iter6_per_type_lr04
- hypothesis: v12 deepen iter6 (per-type lr): single knob vs iter5 family best = top-2 sub-models use learning_rate=0.04 instead of 0.05. v8 tune confirmed global lr=0.05 is saturated; per-type lr is untested. Hypothesis: high-volume types (large sample size per sub-model fit) benefit from slower learning to extract more signal. Other settings unchanged (BLEND=0.4 for top-2, depth=7 for top-2, n_est=8000). Compare to iter5 46287.60 +/- 5737.58.
- observation: cv_mae 46277.64 +/- 5731.06 at 1781.6s. New family best -- second consecutive single-knob lift in the heterogeneity direction (after iter5's BLEND knob).
- comparison: vs iter5 (prior family best) 46287.60, delta_mae = -9.96. vs lane A 46301.57, delta = -23.93. vs v7 anchor 46308.02, delta = -30.38. Cumulative path: depth heterogeneity tied (-6), BLEND=0.4 added -14, lr=0.04 adds another -10. Projected 2-seed mean: 46755.36, vs v7 promoted 46770.55, delta -15.19 -- closer than any prior v12 candidate but still inside noise.
- significance: pooled_std (vs iter5) = sqrt((5731.06^2 + 5737.58^2)/2) = 5734.32; noise_band = 0.25 * 5734.32 = 1433.58. |delta_mae| = 9.96 << 1433 -> tie_within_noise. Single-knob lift is small but the cumulative trend across iter5+iter6 (-20 vs lane A) is now ~1/70 of the noise band -- still tied.
- attribution: one-knob work item; only LOW_LR_VALUE applied to top-2 sub-models (0.05 -> 0.04); verified.
- next_hypothesis: BLEND axis lifted, lr axis lifted. Per-type heterogeneity hypothesis gaining evidence. Iter7 = per-type n_est: top-2 sub-models use n_est=10000 (vs 8000 globally). Hypothesis: high-volume sub-models, fit on smaller batches than the global model, can absorb more trees before overfitting. The global capacity_pair regressed (lane C) because doubling globally hurt, but per-type capacity heterogeneity is a different axis -- only 2 of 16 sub-models scale. Single knob from iter6.

## 20260518-204404-deepen-v7_anchor_per_type_nest10k

- stage: deepen
- feature_lane: v7_anchor_per_type_nest10k
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260518-201230-deepen-v7_anchor_per_type_lr04
- status: keep
- cv_mae: 46283.930324346606
- cv_mae_std: 5731.591055856366
- runtime_seconds: 2246.341468000028
- change_from_previous: deepen_iter7_per_type_nest10k
- hypothesis: v12 deepen iter7 (per-type n_est): single knob vs iter6 family best = top-2 sub-models use n_estimators=10000 (vs 8000 elsewhere). lr=0.04 from iter6 makes slower learning ; more trees can be productive. Per-type capacity != lane C's failed global capacity_pair; only 2 of 16 sub-models scale. Compare to iter6 46277.64 +/- 5731.06.
- observation: cv_mae 46283.93 +/- 5731.59 at 2246.3s. Slight tip back from iter6. Runtime ~25% longer than iter6 (extra 2000 trees on 2 sub-models). Family best stays at iter6.
- comparison: vs iter6 (family best) 46277.64, delta_mae = +6.29 (regression direction). vs lane A 46301.57, delta = -17.64. vs v7 anchor 46308.02, delta = -24.09. Per-type n_est=10000 doesn't add on top of (depth=7 + BLEND=0.4 + lr=0.04); the slower lr already buys what extra trees would.
- significance: pooled_std (vs iter6) = sqrt((5731.59^2 + 5731.06^2)/2) = 5731.33; noise_band = 0.25 * 5731.33 = 1432.83. |delta_mae| = 6.29 << 1432 -> tie_within_noise. Still officially tied, but the directional reversal vs iter6 says n_est=8000 is the local optimum for top-2 sub-models at lr=0.04.
- attribution: one-knob work item; only HIGH_NEST_VALUE applied to top-2 sub-models (8000 -> 10000); verified.
- next_hypothesis: n_est axis at top-2 is flat-to-slightly-negative. Revert n_est=8000 (iter6 anchor) and try per-type mcw next. Iter8 = per-type mcw=3 for top-2 (vs 5 globally). v8 tune confirmed global mcw=5 is locally optimal; per-type lower mcw lets top-2 sub-models fit smaller leaf populations (more flexibility on volume-rich data).

## 20260518-212318-deepen-v7_anchor_per_type_mcw3

- stage: deepen
- feature_lane: v7_anchor_per_type_mcw3
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260518-201230-deepen-v7_anchor_per_type_lr04
- status: keep
- cv_mae: 46294.546510994944
- cv_mae_std: 5775.602065509928
- runtime_seconds: 2451.5843902000342
- change_from_previous: deepen_iter8_per_type_mcw3
- hypothesis: v12 deepen iter8 (per-type mcw): single knob vs iter6 family best = top-2 sub-models use min_child_weight=3 (vs 5 globally). n_est reverted to 8000 uniform (iter7 +6 regression). Hypothesis: top-2 sub-models on volume-rich data benefit from smaller leaf populations (lower mcw = more splits). v8 tune confirmed global mcw=5 is optimal; per-type lower mcw is untested.
- observation: cv_mae 46294.55 +/- 5775.60 at 2451.6s. cv_mae_std slightly higher than recent iters (5775 vs ~5730) -- mcw=3 increased per-fold variance. Regression direction vs family best.
- comparison: vs iter6 (family best) 46277.64, delta_mae = +16.91. vs lane A 46301.57, delta = -7.02. vs v7 anchor 46308.02, delta = -13.47. Per-type mcw=3 hurts -- the leaf-population floor of 5 is load-bearing even for top-2 sub-models. v8's global tune finding holds per-type too.
- significance: pooled_std (vs iter6) = sqrt((5775.60^2 + 5731.06^2)/2) = 5753.38; noise_band = 0.25 * 5753.38 = 1438.34. |delta_mae| = 16.91 << 1438 -> tie_within_noise. Officially tied, but directional regression confirms mcw axis is not useful at top-2.
- attribution: one-knob work item; only LOW_MCW_VALUE applied to top-2 sub-models (5 -> 3); verified.
- next_hypothesis: mcw axis is flat-to-negative. Revert mcw=5 (iter6 anchor). Next axis: per-type subsample. Iter9 = per-type subsample=0.9 for top-2 (vs 0.8 globally). Hypothesis: high-volume types have more data per tree, so higher subsample (more rows per tree) extracts more signal without overfitting risk. Single knob from iter6.
