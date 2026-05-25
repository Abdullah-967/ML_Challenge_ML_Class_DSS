# blend_v2_v7_hgb Notes

## Status

**PARKED at smoke (2/3 lanes reflected; 1 lane timed out).** Both tested mechanisms — linear blending at w=0.7 and residual stacking with 70/30 inner-holdout — regressed significantly versus v7-solo. Diversity hypothesis at this base composition is ruled out.

## Family premise

`blend_v1` (smoke parked) used XGB-light and HGB-default and could not lift below its strongest base. `hgb_v1` (smoke + 8 deepen) plateaued at 49,035, ~2,727 above v7-promoted's 46,308. This family was the highest-EV remaining shot at a global winner: use v7-FULL (the actual best confirmed XGB recipe) as the dominant base and add hgb_v1 iter7 as a diversity base, attempting to lift -100 to -500 MAE via complementary error patterns.

## Bases used

Both fold-safe, both on log1p target:

- **v7-full**: `XGBRegressor(reg:absoluteerror, n_est=8000, lr=0.05, max_depth=6, mcw=5, subsample=0.8, colsample_bytree=0.6, reg_lambda=1.0)` with top-15 per-type sub-models (`n_est=8000` each, blend 0.3). Identical to `experiments/xgboost_v7/current_experiment.py`. Solo cv_mae ≈ 46,308 (seed=42).
- **hgb_v1 iter7**: HGB with `absolute_error`, `max_iter=833`, `lr=0.03`, `leaves=127`, native cats, log1p target. Per-type sub-models k=15 blend=0.4. Features: numerics + cats + `commune_target_enc` + 4 transfer features (no v7 ratios). Solo cv_mae ≈ 49,035.

## Smoke lane results

| Lane | Mechanism | cv_mae | std | Δ vs v7 (46308) | Significance |
|------|-----------|--------|-----|-----------------|--------------|
| A | linear blend, w_v7=0.7 | 47,898.94 | 4,787.11 | **+1,591** | regression (~1.2 bands) |
| B | linear blend, w_v7=0.9 | *timeout* | — | — | killed at 2,400s due to subprocess contention; never produced data |
| C | residual stacking, 70/30 holdout | 49,554.38 | 4,737.79 | **+3,246** | regression (~2.5 bands); worse than lane A |

## Key findings

1. **Linear blend at w_v7=0.7 dragged v7 down by +1,591.** HGB's predictions are biased relative to v7 (HGB systematically wrong in directions that v7 wasn't); the 0.3 HGB weight pulled the blend toward HGB's higher-MAE region.
2. **Variance reduction works as expected.** Lane A std (4,787) is the tightest of any non-blend run in the session vs v7's 5,754 — ensembling DOES reduce per-fold variance. But the mean cost is much larger than the variance savings on MAE.
3. **Residual stacking failed.** Lane C trained HGB on `(y - v7_pred)` on a 30% inner-holdout. HGB-on-residuals produced corrections that pulled the blended prediction back to HGB-solo level (49,554 vs HGB-solo 49,035, tied within noise). The residual signal didn't expose new structure HGB could learn; training on 30% of outer-train was too little data.
4. **Lane A math projects lane B at w=0.9 ≈ 46,838** (linear scaling from lane A's regression): tied with v7 within band 1,323 but never a noise-aware winner. So even the never-completed lane B was unlikely to break v7.

## Why the family was parked

Both mechanisms tested showed v7-solo cannot be beaten by adding HGB as a second base on this dataset. HGB's errors are too correlated with v7's (both are GBM-tree on the same features) and HGB's MAE floor (~49k) is too far above v7's (~46k) for a linear or residual-corrective blend to net positive.

## What was NOT tried (worth a fresh session)

- **Residual stacking with proper 5-fold inner CV** (instead of 70/30 holdout). HGB would see all of outer-train when learning residuals. ~3x compute cost; cleanest fold-safe residual training. May or may not break the ceiling.
- **A different diversity base** that has less-correlated errors with v7:
  - ExtraTrees with absolute_error
  - Quantile GBR (different optimization target)
  - Linear robust + strong feature engineering (totally different inductive bias)
- **Per-row dynamic blending** — weight based on prediction confidence (e.g., higher weight on v7 for rows where v7's leaf has many train rows; higher weight on HGB for outlier rows).
- **Lane B retry on a clean process tree** (no contention) to actually measure the w=0.9 point empirically.

## Decision

Park `blend_v2_v7_hgb` at smoke. The diversity hypothesis at this base composition is structurally dead per the noise-aware regressions in lanes A and C. v7-promoted remains the global winner; do not promote anything from this family.
