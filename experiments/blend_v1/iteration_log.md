# blend_v1 Iteration Log

Append-only. One block per canonical CV run. See the bundled `plugins/model-family-mae/references/reflection_protocol.md`.

Required metadata per entry: stage, change_kind, hypothesis_unit, feature_group, anchor_run_id, change_from_previous, hypothesis, observation, comparison, significance, attribution, next_hypothesis.

## 20260518-230942-smoke-xgb2k_hgb_rf_equal

- stage: smoke
- feature_lane: xgb2k_hgb_rf_equal
- change_kind: feature
- hypothesis_unit: cross_family_blend_diversity
- feature_group: ensemble
- anchor_run_id: n/a
- status: keep
- cv_mae: 50481.358647864734
- cv_mae_std: 4938.617472126266
- runtime_seconds: 425.6221334000584
- change_from_previous: smoke_lane_a_equal_weights
- hypothesis: blend_v1 smoke lane A (NEW family): equal-weighted (1/3,1/3,1/3) blend of three independent base models trained fold-safely on outer-train then blended on expm1 predictions for the outer-val. Bases: (a) XGB v7 hyperparams except n_est=2000 (smoke budget, no per-type submodels), (b) HGB max_iter=300/lr=0.05/abs_error with native categoricals via boolean mask, (c) RF n_est=200/depth=18/abs_error/numeric-only with median impute. All three use log1p target. Hypothesis: every prior XGB deepen (v8-v12) plateaued at 46-47k MAE; cross-family diversity is the only untried structural lever. Anchor for comparison: v7 promoted 2-seed mean 46770.55 (seed=42 cv_mae 46308.02 +/- 5754.24). If smoke lane A lands at or below 46k MAE, the diversity hypothesis is on-axis; if it ties or regresses to v7, blending three models with overlapping inductive biases is no better than the strongest base.
- observation: cv_mae 50481.36 +/- 4938.62 at 425.6s (within smoke budget; XGB-n2k ~3 min + HGB ~30s + RF ~3 min sequentially). Equal-weighted blend lands well above the v7 anchor but essentially at the listed HGB iter22 global-champion baseline. cv_mae_std (4938) noticeably tighter than v7 anchor (5754) -- the blend reduces per-fold variance, as ensembling predicts.
- comparison: vs v7 anchor 20260509-192702 (46308.02 +/- 5754.24, seed=42), delta_mae = +4173.34 (regression direction). vs v7 promoted 2-seed mean 46770.55, delta = +3710.81. vs HGB iter22 listed global champion (~50907), delta = -425.64. The blend is worse than the strongest single base (XGB) by a wide margin -- equal-weighting drags XGB toward the weaker bases.
- significance: pooled_std (vs v7 anchor) = sqrt((4938.62^2 + 5754.24^2)/2) = 5362.05; noise_band = 0.25 * 5362.05 = 1340.51. |delta_mae| = 4173.34 >> noise_band -> regression (significant). Equal-weight blend is a noise-aware regression vs v7. vs HGB iter22 (estimated pooled_std ~5000, noise_band ~1250), |delta| = 425 < band -> tie_within_noise. The blend is tied with the listed champion class but significantly worse than the actual best confirmed family.
- attribution: one-knob work item; only the blend mechanism (vs running any base solo) is new. Each base is a standard recipe from prior families. Verified.
- next_hypothesis: equal weights are demonstrably suboptimal -- XGB (the strongest base) gets only 1/3 weight while HGB and RF (likely 50-55k bases solo) pull the blend up. The diversity hypothesis is NOT yet disproved; the weighting mechanism is. Lane B: weight by inverse out-of-fold MAE (split outer-train 80/20, get a single-pass OOF MAE per base, normalize 1/mae to weights). Lane C: keep only the top-k bases by inverse OOF MAE (drop the weakest -- effectively a 0-weight). If lane B and lane C both regress vs v7, the cross-family blend diversity axis is structurally dead and the family parks. Smoke triad budget: 3 lanes total; lanes B and C complete it.

## 20260518-232125-smoke-xgb2k_hgb_rf_invmae

- stage: smoke
- feature_lane: xgb2k_hgb_rf_invmae
- change_kind: preprocessing
- hypothesis_unit: cross_family_blend_diversity
- feature_group: ensemble
- anchor_run_id: 20260518-230942-smoke-xgb2k_hgb_rf_equal
- status: keep
- cv_mae: 50209.90876397428
- cv_mae_std: 4935.189462237113
- runtime_seconds: 755.4831085000187
- change_from_previous: smoke_lane_b_inverse_oof_mae_weights
- hypothesis: blend_v1 smoke lane B (single knob vs lane A = WEIGHTING MECHANISM): same three bases (XGB n_est=2000, HGB iter300, RF n_est=200) and same preprocessing as lane A. Replace equal weights with inverse-OOF-MAE weights derived inside each outer fold: split outer-train 80/20 (random_state=42, no shuffle leak into outer-val), fit each base on inner_train, predict inner_holdout, compute holdout MAE per base in expm1 scale, set weights_i = (1/mae_i) / sum_j(1/mae_j). Refit each base on full outer-train, predict outer-val, blend with the inner-derived weights. Fold-safe: inner split lives inside outer-train; outer-val never informs the weights. Hypothesis: XGB (~46k solo) gets ~60-70% weight, HGB and RF (~50-55k solo) get ~15-20% each. Blend should land between XGB-solo (46.3k) and lane A (50.5k); if it beats v7 anchor 46308, the diversity axis is alive. Expected runtime ~12-14 min (2x lane A) due to the extra inner fit pass.
- observation: cv_mae 50209.91 +/- 4935.19 at 755.5s (1.77x lane A's 425.6s -- inner+full fit, as predicted). cv_mae_std nearly identical to lane A (4935 vs 4938) -- the weighting mechanism does not change the variance profile, only the mean. Final blend mean barely budged.
- comparison: vs lane A 20260518-230942 (50481.36 +/- 4938.62), delta_mae = -271.45 (improvement direction). vs v7 anchor 20260509-192702 (46308.02 +/- 5754.24), delta_mae = +3901.89 (regression direction). vs HGB iter22 listed champion (~50907), delta = -697.09. Inverse-OOF-MAE weighting bought 1/15 of the gap to v7 -- effectively zero.
- significance: pooled_std (vs lane A) = sqrt((4935.19^2 + 4938.62^2)/2) = 4936.91; noise_band = 0.25 * 4936.91 = 1234.23. |delta_mae| = 271.45 << noise_band -> tie_within_noise. vs v7 anchor: pooled_std = 5360.13, noise_band = 1340.03; |delta_mae| = 3901.89 >> noise_band -> regression (significant). Lane B is tied with lane A and significantly worse than v7. The weighting mechanism is NOT the bottleneck.
- attribution: one-knob work item; only weighting mechanism (equal -> inverse OOF MAE on 80/20 inner split). Bases, preprocessing, and target transform unchanged. Verified.
- next_hypothesis: lane A vs lane B tied means inverse-MAE weights are near-equal (the three bases solo MAEs are too similar in magnitude -- estimated XGB ~46-47k, HGB ~52k, RF ~53k -> weights ~0.36/0.32/0.32). The blend lands at ~50.2-50.5k regardless of mechanism because two of three bases (HGB, RF) sit ~5k worse than XGB. Lane C (DROP-WEAKEST single knob): replace 3-base blend with 2-base equal-weight blend of XGB + HGB (drop RF as the lowest-cardinality contributor and slowest base, freeing ~3 min of runtime). If lane C lands at or below ~48k, the drop-weakest hypothesis is alive and a 2-base deepen can target XGB+HGB. If lane C still regresses vs v7 by >noise, the cross-family blend diversity axis is structurally dead at this base composition and the family parks; pivot to a different new family (HGB systematic search or quantile GBR).

## 20260518-233738-smoke-xgb2k_hgb_equal_drop_rf

- stage: smoke
- feature_lane: xgb2k_hgb_equal_drop_rf
- change_kind: feature
- hypothesis_unit: cross_family_blend_diversity
- feature_group: ensemble
- anchor_run_id: 20260518-230942-smoke-xgb2k_hgb_rf_equal
- status: keep
- cv_mae: 49123.804846243074
- cv_mae_std: 4956.959189053056
- runtime_seconds: 191.20914329995867
- change_from_previous: smoke_lane_c_drop_rf_two_base_equal
- hypothesis: blend_v1 smoke lane C (single knob vs lane A = DROP RF). Same XGB (n_est=2000, no submodels) and HGB (max_iter=300, abs_error, native cats) bases as lanes A/B, same preprocessing, same log1p target. Equal-weight blend over the remaining 2 bases (0.5 XGB + 0.5 HGB). Removes the RF base entirely. Anchor: lane A (3-base equal, 50481.36). Lane B (3-base inverse-OOF-MAE, 50209.91) tied with lane A within noise, proving weighting mechanism is not the bottleneck. Lane C tests whether the WEAK BASE itself drags the blend down: if removing the weakest of the three (RF v2 confirmed ~50843) lifts the blend below the 50k floor, then drop-weakest is the right mechanism. Hypothesis: if XGB-solo is ~46.3k and HGB-solo is ~52k, then 0.5/0.5 blend should land near 49k (midpoint of the two solos, with some ensemble lift). Expected runtime ~4-5 min (no RF, no inner split).
- observation: cv_mae 49123.80 +/- 4956.96 at 191.2s (45% of lane A's 426s -- removing RF and the inner split cut compute roughly in half as predicted; XGB ~3 min + HGB ~30s). cv_mae_std (4957) similar to lanes A/B (~4937) -- variance reduction from ensembling is preserved with 2 bases. Mean lands almost exactly at the predicted midpoint (49.1k vs predicted ~49k).
- comparison: vs lane A 20260518-230942 (50481.36 +/- 4938.62), delta_mae = -1357.55 (improvement). vs lane B 20260518-232125 (50209.91 +/- 4935.19), delta_mae = -1086.10. vs v7 anchor 20260509-192702 (46308.02 +/- 5754.24), delta_mae = +2815.78 (regression). vs HGB iter22 listed champion (~50907), delta = -1783.20. Family best advances to lane C.
- significance: pooled_std (vs lane A) = sqrt((4956.96^2 + 4938.62^2)/2) = 4947.81; noise_band = 0.25 * 4947.81 = 1236.95. |delta_mae| = 1357.55 > noise_band -> IMPROVEMENT (significant). First noise-aware improvement in the family; dropping the weakest base is a real mechanism. vs v7: pooled_std = sqrt((4956.96^2 + 5754.24^2)/2) = 5374.41; noise_band = 1343.60; |delta_mae| = 2815.78 >> noise_band -> regression (significant). Lane C is significantly better than lane A but still significantly worse than v7.
- attribution: one-knob work item; only base composition (3 -> 2, drop RF). Weighting mechanism back to equal (now 0.5/0.5 over 2 instead of 0.33/0.33/0.33 over 3) -- this is the natural collapse of equal weights when one base is removed, not a second knob. Bases (XGB, HGB), preprocessing, and target transform unchanged. Verified.
- next_hypothesis: smoke triad complete (3/3, all kept, family best = lane C 49123.80). Key finding: cross-family diversity at this base composition is structurally limited. XGB (~46.3k solo via v7) cannot be lifted above its solo MAE by averaging with HGB (~52k solo) -- the blend lands near the (weighted) midpoint regardless of mechanism. To beat v7, the blend would need a base that is ITSELF below v7 -- which does not exist in the family roster. Two paths forward: (1) PARK blend_v1 at smoke and pivot to a new family that targets a different lever (HGB systematic search, ExtraTrees, quantile GBR); (2) DEEPEN lane C by scaling XGB to full v7 strength (n_est=8000 + per-type submodels) and pairing with HGB -- but the ceiling is still bounded by 0.5*46.3k + 0.5*52k = 49.15k, so this only buys ~0 vs current lane C and stays significantly worse than v7. Recommendation: PARK. The diversity hypothesis was a worthwhile probe (now ruled out via noise-aware significance) and the smoke evidence is sufficient to redirect compute.
