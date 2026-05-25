# blend_v2_v7_hgb Iteration Log

Append-only. One block per canonical CV run. See the bundled `plugins/model-family-mae/references/reflection_protocol.md`.

Required metadata per entry: stage, change_kind, hypothesis_unit, feature_group, anchor_run_id, change_from_previous, hypothesis, observation, comparison, significance, attribution, next_hypothesis.

## 20260519-101319-smoke-v7full_hgb_iter7_w07

- stage: smoke
- feature_lane: v7full_hgb_iter7_w07
- change_kind: feature
- hypothesis_unit: v7_hgb_stacking_blend
- feature_group: ensemble
- anchor_run_id: n/a
- status: keep
- cv_mae: 47898.944812965856
- cv_mae_std: 4787.109802576885
- runtime_seconds: 1913.7248193001142
- change_from_previous: smoke_lane_a_w07
- hypothesis: blend_v2_v7_hgb smoke lane A (NEW family): fold-safe linear blend of v7-FULL (top-15 sub-models n_est=8000) and hgb_v1 iter7 (HGB + per-type + transfer features + commune target encoding). Initial weight w_v7=0.7, w_hgb=0.3 (v7-heavy). Both bases trained fold-safely on outer-train, predicted on outer-val, blended on expm1 predictions. Premise: HGB-only plateaued at 49035, ~2727 above v7-promoted 46308. The best path to a global winner is BLENDING the strongest existing base (v7) with a diversity base (hgb_v1 iter7). Hypothesis: v7-XGB and HGB have different inductive biases despite both being GBM; blend lifts -100 to -500 vs v7 solo. If iter1 lifts >= 250 (noise band ~1340), the v7-stacking family is a true winner. Expected runtime ~25 min (v7 ~17min + hgb ~8min).
- observation: cv_mae 47898.94 +/- 4787.11 at 1913.7s (within projected envelope). cv_mae_std (4787) NOTABLY tighter than v7 solo (5754) -- the blend reduces per-fold variance by ~17% via ensembling. Mean is significantly above v7 solo.
- comparison: vs v7 anchor (46308.02 +/- 5754.24), delta_mae = +1590.92 (regression). vs hgb_v1 iter7 (49035.15 +/- 4879.42), delta = -1136.21 (improvement direction). The blend lands between the two solo bases as expected from a linear mix, slightly closer to v7 due to the 0.7 weight.
- significance: pooled_std (vs v7) = sqrt((4787.11^2 + 5754.24^2)/2) = 5293.78; noise_band = 0.25 * 5293.78 = 1323.45. |delta_mae| = 1590.92 > band -> regression (significant, ~1.2 bands deep). vs hgb_v1: pooled_std = 4832.69; band = 1208.17; |delta_mae| = 1136.21 < band -> tie_within_noise. The blend at w=0.7 is a noise-aware regression vs v7 but tied with HGB-solo.
- attribution: one-knob work item; only blend mechanism (no blend = solo runs; this iter introduces the 0.7/0.3 weighted average). Both bases are existing recipes (v7-full from xgboost_v7 + hgb_v1 iter7). Verified.
- next_hypothesis: w=0.7 dragged v7 down. Lane B = w_v7=0.9 (HGB only 10%) tests whether lighter HGB injection recovers toward v7. Math projection from lane A: linear scaling = ~+530 vs v7 = ~46838 (tied within band). Lane C (if needed) = residual stacking (HGB on v7 residuals) -- different mechanism entirely.

## 20260519-130315-smoke-v7full_plus_hgb_residual_stack

- stage: smoke
- feature_lane: v7full_plus_hgb_residual_stack
- change_kind: feature
- hypothesis_unit: v7_hgb_residual_stacking
- feature_group: ensemble
- anchor_run_id: 20260519-101319-smoke-v7full_hgb_iter7_w07
- status: keep
- cv_mae: 49554.37726926815
- cv_mae_std: 4737.7930165231055
- runtime_seconds: 2465.6885993999895
- change_from_previous: smoke_lane_c_residual_stacking
- hypothesis: blend_v2_v7_hgb smoke lane C (NEW MECHANISM, NOT linear blending): residual stacking. For each outer fold: (1) split outer-train 70/30 into inner_train and inner_holdout (random_state=42). (2) Fit v7 on inner_train (70%), predict inner_holdout (30%) -- clean OOF v7 predictions. (3) Compute residuals = y_holdout - pred_v7_inner_holdout (price scale, can be negative). (4) Fit HGB on (inner_holdout features, residuals) with absolute_error loss, predicting residuals directly. (5) Fit v7_full on full outer-train, predict outer-val. (6) Predict residuals on outer-val with HGB. (7) final = pred_v7_outer_val + pred_residual_outer_val. Fold-safe: inner split lives inside outer-train; outer-val never seen during training. Hypothesis: if HGB can predict v7 residual patterns, the corrected prediction beats v7 solo. Lane A's linear-blend regression (+1591 at w=0.7) showed HGB-as-prediction is biased relative to v7; residual stacking lets HGB capture only what v7 misses. Expected runtime ~40 min (v7 fit on 70% + v7 fit on 100% + HGB on residuals from 30%, per outer fold).
- observation: cv_mae 49554.38 +/- 4737.79 at 2465.7s (~41 min, within budget). Per-fold MAE: 48564, 48324, 42693, 57368, 50823. cv_mae_std (4738) the TIGHTEST of any blend run -- residual stacking does reduce per-fold variance even more than linear blending. Mean is dramatically worse than lane A.
- comparison: vs v7 anchor (46308.02 +/- 5754.24), delta_mae = +3246.35 (regression). vs lane A (47898.94 +/- 4787.11), delta = +1655.43 (regression direction, residual stacking is WORSE than linear blend). vs hgb_v1 iter7 (49035.15 +/- 4879.42), delta = +519.23 (essentially HGB-solo). Direction: residual stacking pulls the prediction far from v7 toward HGB, with no compensating lift.
- significance: pooled_std (vs v7) = sqrt((4737.79^2 + 5754.24^2)/2) = 5269.31; noise_band = 1317.33. |delta_mae| = 3246.35 >> band -> regression (significant, ~2.5 bands deep). vs lane A: pooled_std = 4762.45; band = 1190.61; |delta_mae| = 1655.43 > band -> regression (significant). vs hgb_v1: pooled_std = 4807.95; band = 1201.99; |delta_mae| = 519.23 < band -> tie_within_noise. The residual-stacking mechanism failed: HGB-on-residuals trained on only 30% of outer-train produced predictions of effectively the same magnitude as HGB-on-target on full outer-train. The corrections did not extract any signal v7 missed; they simply added HGB-noise to v7-pred.
- attribution: one-knob work item (vs lane A); mechanism switched from linear blend (0.7 v7 + 0.3 hgb_y) to residual stacking (v7 + hgb_residual). Same bases. Verified.
- next_hypothesis: BOTH lane A (linear blend at w=0.7, +1591 vs v7) and lane C (residual stacking, +3246 vs v7) regressed significantly vs v7-solo. The diversity hypothesis at this base composition (v7 + hgb_v1 iter7) is structurally dead: HGB does not add prediction signal that v7 is missing. Smoke triad incomplete (2/3 lanes; lane B w=0.9 timed out due to compute contention, never recovered). NEXT ACTION: PARK blend_v2_v7_hgb. Two possible directions to revisit later: (a) residual stacking with proper 5-fold inner CV instead of 70/30 holdout (HGB sees all of outer-train when learning residuals; ~3x compute cost); (b) different diversity base (ExtraTrees, quantile GBR, or a non-tree model) that may have less correlated errors with v7. Family ceiling per this session: linear blend at theoretical w*=0.9 ~= 46838 (projected from lane A math), tied with v7 within noise but never a noise-aware winner.
