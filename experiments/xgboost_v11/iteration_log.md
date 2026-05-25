# xgboost_v11 Iteration Log

Append-only. One block per canonical CV run. See the bundled `plugins/model-family-mae/references/reflection_protocol.md`.

Required metadata per entry: stage, change_kind, hypothesis_unit, feature_group, anchor_run_id, change_from_previous, hypothesis, observation, comparison, significance, attribution, next_hypothesis.

## 20260510-134221-smoke-velocity_only_4

- stage: smoke
- feature_lane: velocity_only_4
- change_kind: feature
- hypothesis_unit: commune_time_velocity
- feature_group: date_time
- anchor_run_id: n/a
- status: keep
- cv_mae: 91748.76480381211
- cv_mae_std: 5632.440679647487
- runtime_seconds: 32.61316479998641
- change_from_previous: smoke_iter1_velocity_only_4
- hypothesis: Smoke iter1 (signal isolation): XGBoost on 4 fold-safe commune-time velocity features (n_txns_prev_60d/180d, avg_built_area_prev_60d, days_since_last_txn). Tests whether commune-time density predicts in isolation. History built from training fold only; lookup strictly less-than row's own date.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260510-134430-smoke-shrunk_v6_anchor_n1000

- stage: smoke
- feature_lane: shrunk_v6_anchor_n1000
- change_kind: feature
- hypothesis_unit: anchor_no_velocity
- feature_group: structural_numeric
- anchor_run_id: n/a
- status: keep
- cv_mae: 48772.080477082185
- cv_mae_std: 4836.538701790976
- runtime_seconds: 150.90576420002617
- change_from_previous: smoke_iter2_shrunk_v6_anchor_n1000
- hypothesis: Smoke iter2: re-establish v6 anchor at n_est=1000 (no velocity features) as v11 family baseline. Lane 3 will add velocity for lift measurement.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260510-134805-smoke-shrunk_v6_anchor_n1000_plus_velocity

- stage: smoke
- feature_lane: shrunk_v6_anchor_n1000_plus_velocity
- change_kind: feature
- hypothesis_unit: commune_time_velocity
- feature_group: date_time
- anchor_run_id: 20260510-134430-smoke-shrunk_v6_anchor_n1000
- status: keep
- cv_mae: 49013.46136523989
- cv_mae_std: 4862.856640407438
- runtime_seconds: 176.70384440000635
- change_from_previous: smoke_iter3_shrunk_v6_plus_velocity
- hypothesis: Smoke iter3: same anchor n=1000 + 4 fold-safe velocity features (n_txns_prev_60d/180d, avg_built_area_prev_60d, days_since_last_txn). Single-knob feature addition. Compare to Lane 2 (48772.08) for clean velocity lift.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260512-114707-deepen-shrunk_v6_anchor_n1000_plus_type_commune_cross

- stage: deepen
- feature_lane: shrunk_v6_anchor_n1000_plus_type_commune_cross
- change_kind: feature
- hypothesis_unit: property_type_commune_interaction
- feature_group: geography
- anchor_run_id: 20260510-134430-smoke-shrunk_v6_anchor_n1000
- status: keep
- cv_mae: 49001.99533352967
- cv_mae_std: 4887.265673786929
- runtime_seconds: 279.44354140001815
- change_from_previous: single_knob=property_type_commune_cross
- hypothesis: v11 reboot smoke (axis E, post-park): on top of shrunk v6 anchor (n_est=1000, family-best 48772.08), add a property_type x commune_first interaction feature (paired categorical / cross encoding). Hypothesis: price-per-type varies sharply by commune and an explicit cross may shortcut what the booster infers across many trees. Strip the parked velocity features. Single-knob feature addition vs the bare shrunk anchor.
- observation: cv_mae 49001.99 +/- 4887.27 at 279.4s. Runtime ~60% higher than smoke3 (176s), attributable to the high-cardinality cross categorical (property_type x ~196 commune_first values, far larger split space than the underlying singletons). Fold-mean is essentially unchanged.
- comparison: vs v11 anchor 20260510-134430 (48772.08 +/- 4836.54), delta_mae = +229.92 (raw regression). vs v11 smoke3 velocity (49013.46), delta = -11.47. vs xgboost_v6 confirmed 2-seed mean 46922.95 (current global champion), delta = +2079.04 -- not in contention.
- significance: pooled_std = sqrt((4836.54^2 + 4887.27^2)/2) = 4862.0; noise_band = 0.25 * pooled_std = 1215.5. |delta_mae vs anchor| = 229.92 < noise_band -> tie_within_noise. The cross does not move the needle; the v6 architecture (commune_first native categorical + per-type submodels) already absorbs the type x commune signal implicitly.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: do not promote. Pattern emerging: v10 axis A (transfer) null, v11 axis B (velocity) tie-regress, v11 axis E (type x commune) tie-regress -- three independent feature axes fail to move the shrunk v6 anchor. Next single-knob deepen iter on v11 should test axis D (geo_granularity: add commune+section paired categorical to test whether the 846-value cadastral granularity carries marginal signal beyond commune_first alone). If axis D also lands within noise, recommend re-parking v11 with the meta-conclusion that simple feature additions on this anchor are exhausted and the plateau is architectural.

## 20260512-115631-deepen-shrunk_v6_anchor_n1000_plus_commune_section_pair

- stage: deepen
- feature_lane: shrunk_v6_anchor_n1000_plus_commune_section_pair
- change_kind: feature
- hypothesis_unit: geo_granularity
- feature_group: geography
- anchor_run_id: 20260510-134430-smoke-shrunk_v6_anchor_n1000
- status: keep
- cv_mae: 48905.056248445406
- cv_mae_std: 5028.13859139432
- runtime_seconds: 200.03418299998157
- change_from_previous: single_knob=commune_section_pair
- hypothesis: v11 deepen iter2 (axis D): on top of the shrunk v6 anchor (n_est=1000, family-best 48772.08), add commune_section_pair = '{commune_first}|{cadastral_first}' as a single native XGBoost categorical. Tests whether the 846-value cadastral granularity carries marginal signal beyond commune_first + cadastral_first independently. Reverts the prior null axis E cross to keep a clean single-knob delta vs the anchor.
- observation: cv_mae 48905.06 +/- 5028.14 at 200.0s. Runtime slightly above anchor (151s) and below axis E (279s); commune+section cardinality (~846 sections) is high but XGBoost native categorical handles it. Fold-mean indistinguishable from anchor.
- comparison: vs v11 anchor 20260510-134430 (48772.08 +/- 4836.54), delta_mae = +132.98 (raw regression). vs v11 axis E (49001.99), delta = -96.94. vs v11 smoke3 velocity (49013.46), delta = -108.40. vs xgboost_v6 confirmed 2-seed mean 46922.95 (current global champion), delta = +1982.11 -- not in contention.
- significance: pooled_std = sqrt((4836.54^2 + 5028.14^2)/2) = 4933.27; noise_band = 0.25 * pooled_std = 1233.32. |delta_mae vs anchor| = 132.98 < noise_band -> tie_within_noise. The commune+section pair adds no marginal signal beyond the two singletons; XGBoost can already synthesize the joint split from independent commune_first and cadastral_first natives.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: do not promote. Four-way null pattern confirmed: axis A (transfer, v10), axis B (velocity, v11 smoke3), axis D (geo_granularity, this run), axis E (type x commune, v11 prior) all tie_within_noise vs the shrunk v6 anchor. Meta-conclusion: simple feature additions on the v6 architecture are exhausted; the plateau is architectural (capacity / model class), not feature-side. Recommend re-park v11 and pivot to either (a) confirm xgboost_v7 iter1 (unconfirmed 46308 raw seed=42) for global-champion candidacy, or (b) start a fresh capacity/architecture family (v12) testing wider per-type submodel coverage, alternate blend weights, or non-XGBoost model class.
