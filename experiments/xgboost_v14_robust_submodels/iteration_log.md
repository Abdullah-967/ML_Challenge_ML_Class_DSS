# xgboost_v14_robust_submodels Iteration Log

Append-only. One block per canonical CV run. See the bundled `plugins/model-family-mae/references/reflection_protocol.md`.

Required metadata per entry: stage, change_kind, hypothesis_unit, feature_group, anchor_run_id, change_from_previous, hypothesis, observation, comparison, significance, attribution, next_hypothesis.

## 20260520-120329-smoke-v12_top4_blend035

- stage: smoke
- feature_lane: v12_top4_blend035
- change_kind: hyperparameter
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260519-012412-deepen-v7_anchor_full_stack_top4
- status: keep
- cv_mae: 46229.22412173117
- cv_mae_std: 5756.498431318216
- runtime_seconds: 2513.0806863000034
- change_from_previous: smoke_lane_a_single_knob_top4_blend_035
- hypothesis: Smoke lane A for xgboost_v14_robust_submodels: anchor xgboost_v12 iter14 seed=42 global-best recipe, change exactly one regularization knob by shrinking top-4 property-type submodel blend weight from 0.40 to 0.35. Hypothesis: lower submodel weight reduces seed/fold variance and overfit while preserving v12 heterogeneity lift. No dataset/test.json inspection; all category levels and train-derived statistics remain fit inside each fold.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-130208-smoke-v12_top4_gamma1

- stage: smoke
- feature_lane: v12_top4_gamma1
- change_kind: hyperparameter
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260519-012412-deepen-v7_anchor_full_stack_top4
- status: keep
- cv_mae: 46245.13025062159
- cv_mae_std: 5743.831340156374
- runtime_seconds: 1634.5459966000053
- change_from_previous: smoke_lane_b_single_knob_top4_gamma_1_0
- hypothesis: Smoke lane B for xgboost_v14_robust_submodels: anchor xgboost_v12 iter14 seed=42 global-best recipe, change exactly one regularization knob by raising top-4 property-type submodel gamma from 0.5 to 1.0. Hypothesis: stronger split penalty reduces specialized submodel overfit and seed/fold variance while preserving v12 heterogeneity lift. No dataset/test.json inspection; all category levels and train-derived statistics remain fit inside each fold.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-133059-smoke-v12_top4_mcw8

- stage: smoke
- feature_lane: v12_top4_mcw8
- change_kind: hyperparameter
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260519-012412-deepen-v7_anchor_full_stack_top4
- status: keep
- cv_mae: 46227.151171101534
- cv_mae_std: 5741.916977639839
- runtime_seconds: 1521.749181399995
- change_from_previous: smoke_lane_c_single_knob_top4_mcw_8
- hypothesis: Smoke lane C for xgboost_v14_robust_submodels: anchor xgboost_v12 iter14 seed=42 global-best recipe, change exactly one regularization knob by raising top-4 property-type submodel min_child_weight from 5 to 8. Hypothesis: stricter leaf eligibility reduces specialized submodel overfit and seed/fold variance while preserving v12 heterogeneity lift. No dataset/test.json inspection; all category levels and train-derived statistics remain fit inside each fold.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-135733-deepen-v12_top4_mcw12

- stage: deepen
- feature_lane: v12_top4_mcw12
- change_kind: hyperparameter
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260520-133059-smoke-v12_top4_mcw8
- status: keep
- cv_mae: 46214.117668739964
- cv_mae_std: 5755.862528803203
- runtime_seconds: 3905.717405100004
- change_from_previous: deepen_iter1_single_knob_top4_mcw_12
- hypothesis: Deepen iter1 for xgboost_v14_robust_submodels: chain from smoke lane C family-best mcw8, change exactly one regularization knob by raising top-4 property-type submodel min_child_weight from 8 to 12. Hypothesis: if mcw8's tiny raw lift came from reducing specialized submodel overfit, a modest further increase may improve stability or reveal the local optimum. No dataset/test.json inspection; all category levels and train-derived statistics remain fit inside each fold.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-150412-deepen-v12_top4_mcw16

- stage: deepen
- feature_lane: v12_top4_mcw16
- change_kind: hyperparameter
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260520-135733-deepen-v12_top4_mcw12
- status: keep
- cv_mae: 46206.41018036008
- cv_mae_std: 5772.093600000894
- runtime_seconds: 1832.7685538000078
- change_from_previous: deepen_iter2_single_knob_top4_mcw_16
- hypothesis: Deepen iter2 for xgboost_v14_robust_submodels: chain from deepen iter1 family-best mcw12, change exactly one regularization knob by raising top-4 property-type submodel min_child_weight from 12 to 16. Hypothesis: mcw12 improved over mcw8, so push the same regularization axis to find the local optimum before introducing another knob. No dataset/test.json inspection; all category levels and train-derived statistics remain fit inside each fold.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-153544-deepen-v12_top4_mcw20

- stage: deepen
- feature_lane: v12_top4_mcw20
- change_kind: hyperparameter
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260520-150412-deepen-v12_top4_mcw16
- status: keep
- cv_mae: 46223.50607455847
- cv_mae_std: 5799.249029907693
- runtime_seconds: 1805.8942066000018
- change_from_previous: deepen_iter3_single_knob_top4_mcw_20
- hypothesis: Deepen iter3 for xgboost_v14_robust_submodels: chain from deepen iter2 family-best mcw16, change exactly one regularization knob by raising top-4 property-type submodel min_child_weight from 16 to 20. Hypothesis: mcw16 improved raw MAE but raised std, so this cautious step checks whether the local optimum continues or whether over-regularization starts to hurt. No dataset/test.json inspection; all category levels and train-derived statistics remain fit inside each fold.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-160817-deepen-v12_top4_mcw16_blend035

- stage: deepen
- feature_lane: v12_top4_mcw16_blend035
- change_kind: hyperparameter
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260520-150412-deepen-v12_top4_mcw16
- status: keep
- cv_mae: 46217.30952839133
- cv_mae_std: 5782.115600987737
- runtime_seconds: 2018.8461649999954
- change_from_previous: deepen_iter4_single_knob_mcw16_blend_035
- hypothesis: Deepen iter4 for xgboost_v14_robust_submodels: chain from deepen iter2 family-best mcw16, change exactly one regularization knob by shrinking top-4 property-type submodel blend weight from 0.40 to 0.35. Hypothesis: mcw16 improved raw MAE but raised fold std; a smaller specialist blend may preserve most of the MCW lift while reducing overfit/variance. No dataset/test.json inspection; all category levels and train-derived statistics remain fit inside each fold.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-164341-deepen-v12_top4_mcw16_blend045

- stage: deepen
- feature_lane: v12_top4_mcw16_blend045
- change_kind: hyperparameter
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260520-150412-deepen-v12_top4_mcw16
- status: keep
- cv_mae: 46201.33927863145
- cv_mae_std: 5764.296691001935
- runtime_seconds: 1715.5205615000013
- change_from_previous: deepen_iter5_single_knob_mcw16_blend_045
- hypothesis: Deepen iter5 for xgboost_v14_robust_submodels: chain from deepen iter2 family-best mcw16, change exactly one regularization knob by increasing top-4 property-type submodel blend weight from 0.40 to 0.45. Hypothesis: after mcw16 regularizes the specialist models, slightly more specialist influence may lower bias without the overfit seen in less-regularized settings. No dataset/test.json inspection; all category levels and train-derived statistics remain fit inside each fold.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-171336-deepen-v12_top4_mcw16_blend050

- stage: deepen
- feature_lane: v12_top4_mcw16_blend050
- change_kind: hyperparameter
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260520-164341-deepen-v12_top4_mcw16_blend045
- status: keep
- cv_mae: 46203.52370142224
- cv_mae_std: 5757.688859021507
- runtime_seconds: 1802.5417767000035
- change_from_previous: deepen_iter6_single_knob_mcw16_blend_050
- hypothesis: Deepen iter6 for xgboost_v14_robust_submodels: chain from deepen iter5 family-best mcw16+blend0.45, change exactly one regularization/blend knob by increasing top-4 property-type submodel blend weight from 0.45 to 0.50. Hypothesis: blend0.45 beat blend0.40 and blend0.35, so probe whether the local optimum continues toward equal global/specialist weight. No dataset/test.json inspection; all category levels and train-derived statistics remain fit inside each fold.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-174448-deepen-v12_top4_mcw16_blend0475

- stage: deepen
- feature_lane: v12_top4_mcw16_blend0475
- change_kind: hyperparameter
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260520-164341-deepen-v12_top4_mcw16_blend045
- status: keep
- cv_mae: 46201.833834762954
- cv_mae_std: 5760.919108485713
- runtime_seconds: 2405.8899052999914
- change_from_previous: deepen_iter7_single_knob_mcw16_blend_0475
- hypothesis: Deepen iter7 for xgboost_v14_robust_submodels: chain from deepen iter5 family-best mcw16+blend0.45, change exactly one blend knob by increasing top-4 property-type submodel blend weight from 0.45 to 0.475. Hypothesis: blend0.45 beat 0.40 and 0.50 regressed slightly, so a midpoint may find the local optimum without adding a second change. No dataset/test.json inspection; all category levels and train-derived statistics remain fit inside each fold.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-182722-deepen-v12_top4_mcw18_blend045

- stage: deepen
- feature_lane: v12_top4_mcw18_blend045
- change_kind: hyperparameter
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260520-164341-deepen-v12_top4_mcw16_blend045
- status: keep
- cv_mae: 46193.17844561076
- cv_mae_std: 5764.411076485694
- runtime_seconds: 3218.0412913000036
- change_from_previous: deepen_iter8_single_knob_mcw18_blend045
- hypothesis: Deepen iter8 for xgboost_v14_robust_submodels: chain from deepen iter5 family-best mcw16+blend0.45, change exactly one regularization knob by raising top-4 property-type submodel min_child_weight from 16 to 18. Hypothesis: mcw20 regressed at blend0.40 and mcw16 is best so far; this local step checks whether the combined blend0.45 recipe prefers slightly more regularization. No dataset/test.json inspection; all category levels and train-derived statistics remain fit inside each fold.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-192219-deepen-v12_top4_mcw20_blend045

- stage: deepen
- feature_lane: v12_top4_mcw20_blend045
- change_kind: hyperparameter
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260520-182722-deepen-v12_top4_mcw18_blend045
- status: keep
- cv_mae: 46218.386377868694
- cv_mae_std: 5801.153637623061
- runtime_seconds: 6301.284045799999
- change_from_previous: deepen_iter9_single_knob_mcw20_blend045
- hypothesis: Deepen iter9 for xgboost_v14_robust_submodels: chain from deepen iter8 family-best mcw18+blend0.45, change exactly one regularization knob by raising top-4 property-type submodel min_child_weight from 18 to 20. Hypothesis: mcw18 improved over mcw16 under blend0.45, so test whether the local optimum continues or peaks at 18. No dataset/test.json inspection; all category levels and train-derived statistics remain fit inside each fold.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-210923-deepen-v12_top4_mcw19_blend045

- stage: deepen
- feature_lane: v12_top4_mcw19_blend045
- change_kind: hyperparameter
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260520-182722-deepen-v12_top4_mcw18_blend045
- status: keep
- cv_mae: 46191.485091668335
- cv_mae_std: 5786.4457699981485
- runtime_seconds: 4835.619449799997
- change_from_previous: deepen_iter10_single_knob_mcw19_blend045
- hypothesis: Deepen iter10 for xgboost_v14_robust_submodels: chain from deepen iter8 family-best mcw18+blend0.45, change exactly one regularization knob by raising top-4 property-type submodel min_child_weight from 18 to 19. Hypothesis: mcw18 beat mcw16 and mcw20 regressed, so this one-step midpoint checks the local optimum before confirmation. No dataset/test.json inspection; all category levels and train-derived statistics remain fit inside each fold.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260520-223056-confirm-v14_mcw19_blend045_seed2026

- stage: confirm
- feature_lane: v14_mcw19_blend045_seed2026
- change_kind: diagnostic
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: 20260520-210923-deepen-v12_top4_mcw19_blend045
- status: confirm
- cv_mae: 47109.63164511476
- cv_mae_std: 2993.440886084268
- runtime_seconds: 1728.2813734000083
- change_from_previous: confirm_seed2026_mcw19_blend045
- hypothesis: Stage 4 confirm for xgboost_v14_robust_submodels: exact deepen iter10 family-best recipe (top-4 submodels with min_child_weight=19 and blend=0.45) evaluated with KFold random_state=2026. This is a confirmation diagnostic only; no recipe, feature, preprocessing, or test-set-derived change is introduced.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.
