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

## 20260518-220613-deepen-v7_anchor_per_type_subsample09

- stage: deepen
- feature_lane: v7_anchor_per_type_subsample09
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260518-201230-deepen-v7_anchor_per_type_lr04
- status: keep
- cv_mae: 46260.049218749176
- cv_mae_std: 5756.6760742211545
- runtime_seconds: 2197.0855826000334
- change_from_previous: deepen_iter9_per_type_subsample09
- hypothesis: v12 deepen iter9 (per-type subsample): single knob vs iter6 family best = top-2 sub-models use subsample=0.9 (vs 0.8 globally). mcw reverted to 5 (iter8 +17 regression), n_est=8000 uniform. Hypothesis: top-2 sub-models have many rows per fold; higher subsample (more rows per tree) extracts more signal.
- observation: cv_mae 46260.05 +/- 5756.68 at 2197.1s. New family best. Third axis (after BLEND and lr) to give a positive single-knob delta on top-2 heterogeneity.
- comparison: vs iter6 (prior family best) 46277.64, delta_mae = -17.59. vs lane A 46301.57, delta = -41.52. vs v7 anchor 46308.02, delta = -47.97. Projected 2-seed mean (if seed=2026 ~ v7's 47233): 46746.57, vs v7 promoted 46770.55, delta -23.98. Closing in but still inside projected noise.
- significance: pooled_std (vs iter6) = sqrt((5756.68^2 + 5731.06^2)/2) = 5743.89; noise_band = 0.25 * 5743.89 = 1435.97. |delta_mae| = 17.59 << 1435 -> tie_within_noise. Cumulative seed=42 lift since lane A (-41.5) still smaller than half the noise band.
- attribution: one-knob work item; only HIGH_SUBS_VALUE applied to top-2 sub-models (0.8 -> 0.9); verified.
- next_hypothesis: subsample axis lifted. Knobs that lifted: BLEND=0.4, lr=0.04, subsample=0.9 (each ~10-15 MAE). Knobs that didn't: depth, top-3 coverage, n_est, mcw. Remaining axis: per-type colsample_bytree. Iter10 = top-2 use colsample_bytree=0.7 (vs 0.6 globally). Hypothesis: more features per tree helps high-volume types fit richer interactions. Iter10 will also hit the deepen min of 10. If it lifts, the heterogeneity stack continues; if it ties, advance to confirm seed=2026 on the best deepen recipe.

## 20260518-224448-deepen-v7_anchor_per_type_colsample07

- stage: deepen
- feature_lane: v7_anchor_per_type_colsample07
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260518-220613-deepen-v7_anchor_per_type_subsample09
- status: keep
- cv_mae: 46251.83963073292
- cv_mae_std: 5741.912885647007
- runtime_seconds: 1831.0369020000217
- change_from_previous: deepen_iter10_per_type_colsample07
- hypothesis: v12 deepen iter10 (per-type colsample_bytree, hits deepen min of 10): single knob vs iter9 family best = top-2 sub-models use colsample_bytree=0.7 (vs 0.6 globally). Hypothesis: more features per tree helps high-volume types capture richer interactions. Anchor: iter9 46260.05 +/- 5756.68.
- observation: cv_mae 46251.84 +/- 5741.91 at 1831.0s. New family best. Fourth axis to give a positive single-knob delta on top-2 heterogeneity (BLEND, lr, subsample, now colsample). Heterogeneity stack: depth=7 + BLEND=0.4 + lr=0.04 + subsample=0.9 + colsample_bytree=0.7 for top-2 only.
- comparison: vs iter9 (prior family best) 46260.05, delta_mae = -8.21. vs lane A 46301.57, delta = -49.73. vs v7 anchor 46308.02, delta = -56.18. Projected 2-seed mean (if seed=2026 ~ v7's 47233): 46742.46, vs v7 promoted 46770.55, delta -28.09. Cumulative path 5 single knobs: -56 MAE at seed=42, -28 projected 2-seed mean. Still tied within projected noise but largest lift in the family.
- significance: pooled_std (vs iter9) = sqrt((5741.91^2 + 5756.68^2)/2) = 5749.30; noise_band = 0.25 * 5749.30 = 1437.32. |delta_mae| = 8.21 << 1437 -> tie_within_noise. Single-knob delta is within noise but consistent direction.
- attribution: one-knob work item; only HIGH_COL_VALUE applied to top-2 sub-models (0.6 -> 0.7); verified.
- next_hypothesis: deepen min met (10/10). Heterogeneity hypothesis is now well-supported -- four of seven axes lifted cumulatively. Remaining untested axes: per-type reg_lambda (top-2 use 0.5 vs 1.0 globally), per-type colsample_bylevel, per-type gamma. With max 15 deepen, can do up to 5 more iters before confirm. Next: iter11 = per-type reg_lambda=0.5 for top-2 (less regularization on volume-rich data). If iter11 also lifts, continue stacking; if it ties/regresses, confirm seed=2026 on iter10 recipe.

## 20260518-231752-deepen-v7_anchor_per_type_reglambda05

- stage: deepen
- feature_lane: v7_anchor_per_type_reglambda05
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260518-224448-deepen-v7_anchor_per_type_colsample07
- status: keep
- cv_mae: 46270.928858386076
- cv_mae_std: 5756.235381904998
- runtime_seconds: 1909.7948687000317
- change_from_previous: deepen_iter11_per_type_reglambda05
- hypothesis: v12 deepen iter11 (per-type reg_lambda): single knob vs iter10 family best = top-2 sub-models use reg_lambda=0.5 (vs 1.0 globally). Stack now: depth=7+BLEND=0.4+lr=0.04+subsample=0.9+colsample=0.7+reg_lambda=0.5 for top-2 only. Hypothesis: less L2 regularization on volume-rich data lets the booster fit sharper structure.
- observation: cv_mae 46270.93 +/- 5756.24 at 1909.8s. Tipped back vs iter10. Family best stays iter10.
- comparison: vs iter10 (family best) 46251.84, delta_mae = +19.09. vs v7 anchor 46308.02, delta = -37.09. Per-type reg_lambda=0.5 hurts at top-2 -- the L2 regularization at 1.0 is load-bearing on top of all the other heterogeneity knobs.
- significance: pooled_std (vs iter10) = sqrt((5756.24^2 + 5741.91^2)/2) = 5749.08; noise_band = 0.25 * 5749.08 = 1437.27. |delta_mae| = 19.09 << 1437 -> tie_within_noise. Officially tied, but directional reversal confirms reg_lambda axis is not productive.
- attribution: one-knob work item; only LOW_RLAM_VALUE applied to top-2 sub-models (1.0 -> 0.5); verified.
- next_hypothesis: deepen at 11/15. iter10 (-56 vs v7 seed=42) is family best with five lifted knobs (depth=7, BLEND=0.4, lr=0.04, subsample=0.9, colsample=0.7). Remaining axes (per-type gamma, per-type colsample_bylevel) are increasingly speculative and the marginal lift would push further out into noise. Time-cost of more deepen iters (~30 min each) outweighs expected gain. Advance to STAGE 4 CONFIRM: run iter10 recipe with KFold seed=2026 to test seed agreement. If 2-seed mean beats v7 2-seed mean (46770.55) by a noise-aware margin, promote. If it ties within noise, park v12 as a confirmed within-noise variant.

## 20260518-235152-deepen-v12_iter10_confirm_seed2026

- stage: confirm
- feature_lane: v12_iter10_confirm_seed2026
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260518-224448-deepen-v7_anchor_per_type_colsample07
- status: keep
- cv_mae: 47186.56089002958
- cv_mae_std: 3025.0900445921907
- runtime_seconds: 1979.4192719000275
- change_from_previous: confirm_iter10_recipe_seed2026
- hypothesis: v12 STAGE 4 CONFIRM: iter10 family-best recipe at KFold seed=2026 (alternate shuffled fold split). Recipe = per-type heterogeneity stack (depth=7, BLEND=0.4, lr=0.04, subsample=0.9, colsample_bytree=0.7 for top-2 volume types UNE MAISON + UN APPARTEMENT; default values for the other 13 sub-models and the global model). Tests seed agreement before any global-winner claim. v7 promoted seed=42 is 46308.02, seed=2026 is 47233.08 (2-seed mean 46770.55, fold gap +925). If v12 iter10's seed=2026 is in v7's seed=2026 ballpark or better, 2-seed mean comparison decides promote vs park. iter10 seed=42 was 46251.84 (-56 vs v7 seed=42).
- observation: cv_mae 47186.56 +/- 3025.09 at 1979.4s. v12 iter10 at seed=2026 beats v7 at seed=2026 (47233.08) by -46.52. cv_mae_std at seed=2026 is much tighter than seed=42 (3025 vs 5742) -- consistent with v7's seed pattern (3052 vs 5754). Seed agreement EXCELLENT: lift is -56 at seed=42 and -47 at seed=2026.
- comparison: v12 iter10 2-seed mean = (46251.84 + 47186.56)/2 = 46719.20. v7 2-seed mean 46770.55. **2-seed mean delta = -51.35**. Seed split: -56.18 (seed=42) and -46.52 (seed=2026). Consistent directional improvement on independent fold splits.
- significance: pooled_std (2-seed mean comparison): seed=42 pooled_std = sqrt((5741.91^2 + 5754.24^2)/2) = 5748.08, seed=2026 pooled_std = sqrt((3025.09^2 + 3051.72^2)/2) = 3038.45. Both 2-seed mean noise bands (0.25 * pooled) are 1437 (seed=42) and 760 (seed=2026). |delta| = 51 is far below both -> tie_within_noise. Per protocol: NOT a noise-aware win. The -51 mean is a real but small directional improvement, not a promotable global-champion delta.
- attribution: confirm-stage replicate of iter10 recipe; only seed differs (42 -> 2026); recipe verified identical to iter10's experiment.py.
- next_hypothesis: v12 family completed (smoke=3, deepen=11, confirm=1). Family best = iter10 at 46251.84 seed=42 / 47186.56 seed=2026 / 46719.20 2-seed mean. vs v7 promoted (2-seed mean 46770.55): -51.35 mean, consistent at both seeds, within noise. Per CLAUDE.md + search_policy.md: "A within-noise tie versus the global champion is NOT grounds for promotion to global champion." Honest framing: v12 is a CONFIRMED WITHIN-NOISE DIRECTIONAL IMPROVEMENT over v7. The user's "by far" target (-2200+) is not reached. Recommend: PARK v12 with promotable-candidate report, surface to user, let them decide promote (small lift, real direction) vs park (honest noise-aware reading) vs continue (deepen iter12-15 might add another -30 within budget).

## 20260519-004232-deepen-v7_anchor_per_type_gamma05

- stage: deepen
- feature_lane: v7_anchor_per_type_gamma05
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260518-224448-deepen-v7_anchor_per_type_colsample07
- status: keep
- cv_mae: 46248.96888263258
- cv_mae_std: 5743.912438915974
- runtime_seconds: 1211.060635700007
- change_from_previous: deepen_iter12_per_type_gamma05
- hypothesis: v12 deepen iter12 (per-type gamma): single knob vs iter10 family best = top-2 sub-models use gamma=0.5 (vs 0 default). Stack: depth=7+BLEND=0.4+lr=0.04+subsample=0.9+colsample=0.7+gamma=0.5 for top-2. Hypothesis: split penalty regularization helps high-capacity sub-models avoid overfitting on noisy features. v8 tune didn't probe gamma; untested axis.
- observation: cv_mae 46248.97 +/- 5743.91 at 1211.1s. Marginal new family best by -2.87 vs iter10. Runtime notably shorter (1211 vs ~1830 for iter10) -- gamma penalty caused early branch terminations, fewer splits per tree.
- comparison: vs iter10 (prior family best) 46251.84, delta_mae = -2.87. vs v7 anchor 46308.02, delta_mae = -59.05. Projected 2-seed mean (using v12 iter10 seed=2026 47186.56 as proxy): ~46717.77, vs v7 promoted 46770.55, delta -52.78.
- significance: pooled_std (vs iter10) = sqrt((5743.91^2 + 5741.91^2)/2) = 5742.91; noise_band = 0.25 * 5742.91 = 1435.73. |delta_mae| = 2.87 << 1435 -> tie_within_noise. Sixth axis to lift, but tiny -- this is sampling noise rather than a real lift.
- attribution: one-knob work item; only HIGH_GAMMA_VALUE applied to top-2 sub-models (0 -> 0.5); verified.
- next_hypothesis: iter12 is essentially identical to iter10 (-3 MAE in fold noise). The heterogeneity stack is saturated -- ~6 axes lift cumulatively, the rest tie. Remaining deepen budget: 3 iters (13, 14, 15). Try iter13 = extend full stack to top-3 (add TERRAIN DE TYPE TERRE ET PRE to DEEP_SUBMODEL_TYPES). Previously iter1 (just depth=7 for top-3) tied lane A; now testing whether the full stack on top-3 makes a different difference.

## 20260519-010406-deepen-v7_anchor_full_stack_top3

- stage: deepen
- feature_lane: v7_anchor_full_stack_top3
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260519-004232-deepen-v7_anchor_per_type_gamma05
- status: keep
- cv_mae: 46230.01753912082
- cv_mae_std: 5747.868578143861
- runtime_seconds: 1105.152979800012
- change_from_previous: deepen_iter13_full_stack_top3
- hypothesis: v12 deepen iter13 (extend full heterogeneity stack to top-3): single knob vs iter12 family best = grow DEEP_SUBMODEL_TYPES tuple from top-2 to top-3 (add TERRAIN DE TYPE TERRE ET PRE). All 6 heterogeneity knobs (depth=7, BLEND=0.4, lr=0.04, subsample=0.9, colsample=0.7, gamma=0.5) now apply to the third type too. Iter1 previously tested top-3 with just depth=7 and tied; testing whether richer stack lifts on top-3.
- observation: cv_mae 46230.02 +/- 5747.87 at 1105.2s. Largest single-knob lift since iter9 (subsample=0.9). The full stack of 6 knobs on top-3 unlocks lift that depth-alone on top-3 (iter1) did not. Suggests coverage AND knob bundling matter together for the third type.
- comparison: vs iter12 (prior family best) 46248.97, delta_mae = -18.95. vs lane A 46301.57, delta = -71.55. vs v7 anchor 46308.02, delta = -78.00. vs iter1 (depth-only top-3) 46311.74, delta = -81.72 -- the richer stack contributes most of the third-type lift, not just coverage.
- significance: pooled_std (vs iter12) = sqrt((5747.87^2 + 5743.91^2)/2) = 5745.89; noise_band = 0.25 * 5745.89 = 1436.47. |delta_mae| = 18.95 << 1436 -> tie_within_noise. Officially tied vs iter12, but the cumulative seed=42 trajectory now -78 vs v7 anchor (was -56 at iter10 confirm). Projected 2-seed mean ~46698 vs v7 46770, delta ~-72 mean.
- attribution: one-knob work item; only DEEP_SUBMODEL_TYPES tuple grew (top-2 -> top-3); verified.
- next_hypothesis: coverage axis is alive when combined with the full stack. Try iter14 = extend to top-4 (add TERRAIN DE TYPE TAB, 1841 records ~7%). If iter14 also lifts, top-4 stays; if it ties/regresses, top-3 is the local optimum on coverage. Last deepen iter (15) reserved for re-confirming iter13 OR a final orthogonal knob (e.g., per-type lr fine-tune to 0.035).

## 20260519-012412-deepen-v7_anchor_full_stack_top4

- stage: deepen
- feature_lane: v7_anchor_full_stack_top4
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260519-010406-deepen-v7_anchor_full_stack_top3
- status: keep
- cv_mae: 46228.370554593836
- cv_mae_std: 5738.060371155447
- runtime_seconds: 1116.620257499977
- change_from_previous: deepen_iter14_full_stack_top4
- hypothesis: v12 deepen iter14 (extend full heterogeneity stack to top-4): single knob vs iter13 family best = grow DEEP_SUBMODEL_TYPES to top-4 (add TERRAIN DE TYPE TAB, 1841 records). Tests whether coverage trend continues; iter13 lifted -19 vs iter12 when extending from top-2 to top-3 with the full stack.
- observation: cv_mae 46228.37 +/- 5738.06 at 1116.6s. Marginal new family best (-1.65 vs iter13). Top-4 is essentially indistinguishable from top-3 -- coverage axis has plateaued.
- comparison: vs iter13 (prior family best) 46230.02, delta_mae = -1.65 (rounding noise). vs v7 anchor 46308.02, delta = -79.65. Top-4's contribution is statistically zero -- the third type added real lift (iter13 -19), the fourth adds nothing.
- significance: pooled_std (vs iter13) = sqrt((5738.06^2 + 5747.87^2)/2) = 5742.97; noise_band = 0.25 * 5742.97 = 1435.74. |delta_mae| = 1.65 << 1435 -> tie_within_noise. iter14 is effectively iter13 with a non-contributing 4th type.
- attribution: one-knob work item; only DEEP_SUBMODEL_TYPES tuple grew (top-3 -> top-4); verified.
- next_hypothesis: coverage axis plateaued at top-3. Iter15 (final deepen slot) should test the most promising orthogonal knob still untested. Two candidates: (a) per-type lr fine-tune 0.04 -> 0.035 -- the lr axis lifted from 0.05 to 0.04 (iter6 -10 MAE), might extend further; (b) revert top-4 and keep top-3, then try iter15 = per-type subsample fine-tune 0.9 -> 0.95. Pick (a) since lr has a stronger track record of axis-direction lift. Recipe for iter15: top-4 (matches iter14) + lr=0.035 for those 4 types.

## 20260519-014414-deepen-v7_anchor_per_type_lr035_top4

- stage: deepen
- feature_lane: v7_anchor_per_type_lr035_top4
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260519-012412-deepen-v7_anchor_full_stack_top4
- status: keep
- cv_mae: 46274.94072533639
- cv_mae_std: 5736.648519117693
- runtime_seconds: 1146.6475833999575
- change_from_previous: deepen_iter15_per_type_lr035_top4
- hypothesis: v12 deepen iter15 (final, per-type lr fine-tune): single knob vs iter14 family best = LOW_LR_VALUE 0.04 -> 0.035 for top-4 sub-models. lr axis is the only knob with proven directional lift (0.05->0.04 gave -10 at iter6); pushing further to extract residual signal. Last deepen slot in the 15-iter budget.
- observation: cv_mae 46274.94 +/- 5736.65 at 1146.6s. Tipped back vs iter14. lr=0.035 is too slow; family best stays iter14.
- comparison: vs iter14 (family best) 46228.37, delta_mae = +46.57 (regression direction). vs v7 anchor 46308.02, delta = -33.08. lr axis has a local optimum at 0.04 -- pushing lower causes undertraining at the n_est=8000 budget.
- significance: pooled_std (vs iter14) = sqrt((5736.65^2 + 5738.06^2)/2) = 5737.36; noise_band = 0.25 * 5737.36 = 1434.34. |delta_mae| = 46.57 << 1434 -> tie_within_noise. Officially tied, but directional regression confirms 0.04 is the per-type lr local optimum.
- attribution: one-knob work item; only LOW_LR_VALUE changed (0.04 -> 0.035); verified.
- next_hypothesis: DEEPEN COMPLETE (15/15). Family best = iter14: cv_mae 46228.37 +/- 5738.06 at seed=42, -79.65 vs v7 anchor. Recipe: full heterogeneity stack (depth=7, BLEND=0.4, lr=0.04, subsample=0.9, colsample=0.7, gamma=0.5) applied to top-4 property_types (UNE MAISON, UN APPARTEMENT, TERRAIN DE TYPE TERRE ET PRE, TERRAIN DE TYPE TAB). Advance to STAGE 4 CONFIRM v2: run iter14 recipe at seed=2026 to validate. iter10's earlier confirm gave -47 at seed=2026 -- iter14's lift is bigger at seed=42, so projected seed=2026 lift should be ~-65 ish. If 2-seed mean delta vs v7 (46770.55) is < -noise_band, promote; else park as confirmed within-noise variant.

## 20260519-020504-deepen-v12_iter14_confirm_seed2026

- stage: confirm
- feature_lane: v12_iter14_confirm_seed2026
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: n_a
- anchor_run_id: 20260519-012412-deepen-v7_anchor_full_stack_top4
- status: keep
- cv_mae: 47201.91287259802
- cv_mae_std: 3105.249147563912
- runtime_seconds: 1141.683905999991
- change_from_previous: confirm_iter14_recipe_seed2026
- hypothesis: v12 STAGE 4 CONFIRM v2: iter14 family-best recipe at KFold seed=2026. Recipe = full 6-knob heterogeneity stack (depth=7, BLEND=0.4, lr=0.04, subsample=0.9, colsample=0.7, gamma=0.5) on top-4 property_types. iter14 seed=42 was 46228.37 (-80 vs v7 anchor). iter10 (smaller stack) at seed=2026 was 47186.56; iter14 with the full stack on top-4 should land below that. 2-seed mean vs v7 promoted 46770.55 decides promote/park.
- observation: cv_mae 47201.91 +/- 3105.25 at 1141.7s. iter14 at seed=2026 lands BETWEEN iter10 confirm seed=2026 (47186.56) and v7 seed=2026 (47233.08) -- slightly worse than iter10 at this seed. The expanded stack (top-4, gamma) gave -80 at seed=42 but only -31 at seed=2026; seed=42 lift was partially fold-luck.
- comparison: iter14 2-seed mean = (46228.37 + 47201.91)/2 = 46715.14. v7 2-seed mean 46770.55. **2-seed mean delta = -55.41** (vs iter10 confirm -51.35; barely better despite the deeper stack). Seed split: -79.65 (seed=42), -31.17 (seed=2026). Seed agreement WEAKER than iter10 (-56/-47); seed=42 single-seed lift was somewhat amplified.
- significance: pooled_std seed=42 = 5749 (band 1437), pooled_std seed=2026 = sqrt((3105.25^2 + 3051.72^2)/2) = 3078 (band 770). |delta| 55 << both bands -> tie_within_noise. Per protocol: NOT a noise-aware win. v12 iter14 is a CONFIRMED WITHIN-NOISE DIRECTIONAL IMPROVEMENT over v7, slightly better than iter10's confirmed version but still in the same tied-vs-noise regime.
- attribution: confirm-stage replicate of iter14 recipe; only seed differs (42 -> 2026); recipe verified identical to iter14's experiment.py.
- next_hypothesis: FAMILY FINAL. xgboost_v12 completed full budget (smoke=3, deepen=15, confirm=2). Family best 2-seed mean = 46715.14 (iter14 recipe). Delta vs v7 promoted (46770.55) = -55.41, within noise on both seeds. Per CLAUDE.md + search_policy.md: tie_within_noise is NOT promotion-eligible. The user's "by far" target (-2200+) was structurally not reachable via pure-XGB heterogeneity on the v7 anchor. RECOMMEND: surface to user with the two promotable-candidate options (iter10 and iter14, both within-noise). Either park v12 honestly (v7 stays champion) or override-promote v12 iter14 with honest framing ("confirmed directional improvement", not noise-aware win).
