# xgboost_v13_seed_ensemble Notes

## Status

**PARKED at smoke (2/3 lanes tested).** Seed bagging of v7-full failed to beat v7-solo in both averaging schemes (price-space and log-space). The result implies v7's errors are dominated by model BIAS, not variance, and thus bagging across XGB random_state values cannot help.

## Family premise

Every other approach in the session had either tied v7 or regressed. v7 is the strongest single base. The cheapest path to a noise-aware lift was VARIANCE REDUCTION via seed bagging — train the v7 recipe at multiple XGB `random_state` values and aggregate predictions. Math predicted -300 to -800 typical case, -2400 best case (independent errors), tied worst case.

## Bases

Three v7-full instances at seeds {42, 2026, 1234}. Identical hyperparameters:
- `XGBRegressor(reg:absoluteerror, n_est=8000, lr=0.05, max_depth=6, mcw=5, subsample=0.8, colsample_bytree=0.6, reg_lambda=1.0)`
- Top-15 per-type sub-models with blend=0.3
- log1p target
- Fold-safe: each seed fits independently on outer-train, predicts outer-val

## Smoke results

| Lane | Aggregation | cv_mae | std | Δ vs v7 (46308) | Δ vs lane A | Significance |
|------|-------------|--------|-----|------------------|-------------|--------------|
| A | mean of expm1(pred) (price-space) | 47,863.11 | 4,850.75 | **+1,555** | — | regression (~1.2 bands) |
| B | expm1(mean(log_pred)) (log-space) | 48,029.76 | 4,927.42 | **+1,722** | +167 (tied) | regression (~1.3 bands) |

## Key findings

1. **Bagging did not help and slightly hurt.** Lane A regressed +1,555, lane B +1,722. Lane B was supposed to be the unbiased version but landed worse than lane A; the Jensen-bias hypothesis was wrong — the actual issue is correlated errors.
2. **v7's errors across seeds are highly correlated.** XGB's stochasticity (`subsample=0.8`, `colsample_bytree=0.6`) provides too little decorrelation when the model bias dominates the noise. The 2-seed v7 confirm (46,770 mean) was already a hint — averaging seeds *inflated* the metric vs the best single seed.
3. **The "best" seed=42 result (46,308) is structurally hard to beat by aggregating v7-variants.** It reflects an inherently good alignment between this particular KFold split and the v7 recipe. Other seeds train weaker per-this-split models and drag the average up.
4. **The two averaging spaces (price-space vs log-space) are not significantly different here.** Jensen bias requires high per-prediction variance which v7 doesn't have on this dataset.

## What was NOT tried (worth a fresh session)

- **Median-of-5+ seeds**: with N≥5 seeds, the median becomes a robust aggregator that may outperform the mean if a few seeds produce outlier-bad predictions. Would cost ~5x v7 compute.
- **Mixed-recipe bagging**: average v7 at seed=42 with a slightly-different recipe (e.g., max_depth=7 or colsample=0.8) instead of pure seed variants. Introduces bias diversity, not just variance.
- **Quantile regression bagging**: aggregate models that predict quantile (median) instead of mean target. May give different fold-level behavior.

## Decision

Park `xgboost_v13_seed_ensemble` at smoke. The seed-bagging avenue is structurally dead at this dataset/model. v7-solo remains the global winner; no v7-derivative aggregation tested in this session beats it.
