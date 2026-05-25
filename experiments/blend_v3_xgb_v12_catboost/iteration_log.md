# blend_v3_xgb_v12_catboost Iteration Log

Append-only. One block per canonical CV run. See the bundled `plugins/model-family-mae/references/reflection_protocol.md`.

Required metadata per entry: stage, change_kind, hypothesis_unit, feature_group, anchor_run_id, change_from_previous, hypothesis, observation, comparison, significance, attribution, next_hypothesis.

## 20260524-152800-smoke-xgbv12_plus_catv1_fast_w025

- stage: smoke
- feature_lane: xgbv12_plus_catv1_fast_w025
- change_kind: n/a
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: n/a
- status: timeout
- cv_mae: None
- cv_mae_std: None
- runtime_seconds: 600.1300993999994
- change_from_previous: 0.75*xgboost_v12_best_experiment+0.25*catboost_v1_fast,catboost(iter=1000,lr=0.05,depth=6,l2=8.0,min_data_in_leaf=20,subsample=0.8,loss=MAE,log1p)
- hypothesis: blend_v3_xgb_v12_catboost smoke lane A (NEW family): blend the stored xgboost_v12 family-best checkpoint with a faster CatBoost diversity source. Recipe: 0.75 * xgboost_v12 best_experiment + 0.25 * catboost_v1 with MAE loss, log1p target, iterations=1000, depth=6, learning_rate=0.05, l2=8.0, min_data_in_leaf=20, subsample=0.8. Local one-fold debug improved xgboost_v12 from 46726 to 46422, so this is the first new-family candidate with a plausible path below the 46191 global best. Single family change = add the CatBoost blend branch at fixed weight 0.25.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.
