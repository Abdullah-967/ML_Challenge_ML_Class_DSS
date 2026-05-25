# xgboost_v15_geo_stats Iteration Log

Append-only. One block per canonical CV run. See the bundled `plugins/model-family-mae/references/reflection_protocol.md`.

Required metadata per entry: stage, change_kind, hypothesis_unit, feature_group, anchor_run_id, change_from_previous, hypothesis, observation, comparison, significance, attribution, next_hypothesis.

## 20260520-221335-smoke-v14_anchor_plus_commune_te_log_s50

- stage: smoke
- feature_lane: v14_anchor_plus_commune_te_log_s50
- change_kind: feature
- hypothesis_unit: commune_target_encoding
- feature_group: geography
- anchor_run_id: 20260520-164341-deepen-v12_top4_mcw16_blend045
- status: discard
- cv_mae: 47026.62010678003
- cv_mae_std: 5608.126320851039
- runtime_seconds: 1770.5851530999644
- change_from_previous: single_knob=commune_target_encoding_log_s50_on_v14_best
- hypothesis: Smoke lane A: add fold-safe smoothed log-target encoding on commune_first only on top of the xgboost_v14 robust-submodels best run. Single feature-unit change; architecture and submodel heterogeneity stay fixed.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-224356-smoke-v14_anchor_plus_cadastral_te_log_s50

- stage: smoke
- feature_lane: v14_anchor_plus_cadastral_te_log_s50
- change_kind: feature
- hypothesis_unit: cadastral_target_encoding
- feature_group: geography
- anchor_run_id: 20260520-164341-deepen-v12_top4_mcw16_blend045
- status: discard
- cv_mae: 48702.263050981375
- cv_mae_std: 5013.243075504965
- runtime_seconds: 1865.8609293000773
- change_from_previous: single_knob=cadastral_target_encoding_log_s50_on_v14_best
- hypothesis: Smoke lane B: add fold-safe smoothed log-target encoding on cadastral_first only on top of the xgboost_v14 robust-submodels best run. Single feature-unit change; architecture and submodel heterogeneity stay fixed.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-231536-smoke-v14_anchor_plus_pair_te_log_s50

- stage: smoke
- feature_lane: v14_anchor_plus_pair_te_log_s50
- change_kind: feature
- hypothesis_unit: geo_granularity
- feature_group: geography
- anchor_run_id: 20260520-164341-deepen-v12_top4_mcw16_blend045
- status: discard
- cv_mae: 48039.726383769615
- cv_mae_std: 4941.05713628756
- runtime_seconds: 1804.6630311000627
- change_from_previous: single_knob=commune_section_pair_target_encoding_log_s50_on_v14_best
- hypothesis: Smoke lane C: add fold-safe smoothed log-target encoding on commune_section_pair only on top of the xgboost_v14 robust-submodels best run. Single geography-granularity feature-unit change; architecture and submodel heterogeneity stay fixed.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.
