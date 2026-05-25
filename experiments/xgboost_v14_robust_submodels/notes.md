# xgboost_v14_robust_submodels Notes

## Status

**Submission candidate / human-review stage.** Smoke=3, deepen=10, confirm=1.
This family is a robustness-oriented successor to `xgboost_v12`.

Target to beat: `xgboost_v12` iter14 at `46228.370555` seed=42 MAE, with
alternate seed=2026 confirm at `47201.912873`. This family treats seed
stability as part of the bar, not as an afterthought.

## Best Result

- recipe: v12 top-4 robust submodels with top-4 `min_child_weight=19` and
  top-4 blend weight `0.45`
- seed=42 cv_mae: **46,191.49 +/- 5,786.45**
  (`20260520-210923-deepen-v12_top4_mcw19_blend045`)
- seed=2026 cv_mae: **47,109.63 +/- 2,993.44**
  (`20260520-223056-confirm-v14_mcw19_blend045_seed2026`)
- 2-seed mean: **46,650.56**
- delta vs v7 2-seed mean 46,770.55: **-119.99**
- delta vs v12 2-seed mean 46,715.14: **-64.58**

## Decision

Treat v14 as the current best submission candidate, not a noise-aware global
champion claim. It improves the two-seed mean versus v7 and v12, but the lift is
small relative to fold/seed noise. The plugin promotion report for the confirmed
row returns `decision_required=human_review`.

## Next Action

Package-local `predicted.json` and `predicted.zip` live under
`experiments/xgboost_v14_robust_submodels/notebooks/xgboost_v14_robust_submodels/`
and have been package-checked: `predicted.zip` contains exactly one entry named
`predicted.json`; the JSON has 6,843 objects shaped as
`{"property_value": float}`.

Further pure-XGBoost split or parameter tuning is not recommended from the
recorded evidence. The remaining plausible improvement paths are fresh,
explicitly approved long-run families with genuinely different signal, such as
external commune-level data or a new non-XGB diversity base.
