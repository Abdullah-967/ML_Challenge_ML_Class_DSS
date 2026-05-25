# catboost_v1 Iteration Log

Append-only. One block per canonical CV run. See the bundled `plugins/model-family-mae/references/reflection_protocol.md`.

Required metadata per entry: stage, change_kind, hypothesis_unit, feature_group, anchor_run_id, change_from_previous, hypothesis, observation, comparison, significance, attribution, next_hypothesis.

## 20260524-143029-smoke-v14_anchor_native_cats

- stage: smoke
- feature_lane: v14_anchor_native_cats
- change_kind: n/a
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: n/a
- status: timeout
- cv_mae: None
- cv_mae_std: None
- runtime_seconds: 600.1435135000002
- change_from_previous: CatBoostRegressor(iter=1200,lr=0.05,depth=8,l2=8.0,subsample=0.8,min_data_in_leaf=20,loss=MAE,log1p),v14_anchor_native_cats,date_ordinal+ratios+built_rel_type,native_cat_geo_property
- hypothesis: catboost_v1 smoke lane A (NEW family): full global-champion-style backbone. Keep the best-known numeric/date/ratio geometry from the current XGBoost champion class (date_ordinal, derived ratios, built_rel_type) plus native categorical property/transaction/geography fields, but remove all XGBoost-only submodels and blends. Single family change = swap the booster to CatBoost with ordered categorical handling. Hypothesis: CatBoost can extract cleaner signal from high-cardinality commune/cadastral categories than the now-saturated XGBoost branch and is the most credible new-family path to beat the 46.19k global bar.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.
