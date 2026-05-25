# linear_robust Iteration Log

Append-only. One block per canonical CV run. See the bundled `plugins/model-family-mae/references/reflection_protocol.md`.

Required metadata per entry: stage, change_kind, hypothesis_unit, feature_group, anchor_run_id, change_from_previous, hypothesis, observation, comparison, significance, attribution, next_hypothesis.

## 20260521-014137-smoke-baseline_numeric

- stage: smoke
- feature_lane: baseline_numeric
- change_kind: n/a
- hypothesis_unit: n/a
- feature_group: n/a
- anchor_run_id: n/a
- status: keep
- cv_mae: 126283.13260384409
- cv_mae_std: 17859.075791888274
- runtime_seconds: 5.696167299989611
- change_from_previous: single_knob=baseline_numeric
- hypothesis: smoke test for linear_robust using baseline_numeric
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.
