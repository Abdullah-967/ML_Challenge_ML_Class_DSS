# blend_v1 Notes

## Status

**PARKED at smoke.** Cross-family blend (XGB-light + HGB + RF) cannot reach the v7 plateau because no individual base in the composition is itself near v7.

## Family premise

Every prior XGB-flavored deepen (v8-v12) plateaued around 46-47k MAE. Cross-family diversity was the only structurally untried lever — combine three independent gradient/tree families inside each CV fold, blend on `expm1` predictions.

## Bases used (smoke)

All fold-safe, all on log1p target:

- **XGB**: v7-style hyperparams except `n_est=2000` (smoke budget), no per-type sub-models. ~3-4 min CV total.
- **HGB**: `HistGradientBoostingRegressor` with `absolute_error`, `max_iter=300`, `lr=0.05`, native categoricals via boolean mask. ~30s CV total.
- **RF**: `RandomForestRegressor` with `criterion=absolute_error`, `n_est=200`, `depth=18`, numeric-only with median impute. ~3-4 min CV total.

## Smoke triad results

| Lane | Mechanism | cv_mae | std | Δ vs v7 (46308) | Significance |
|------|-----------|--------|-----|-----------------|--------------|
| A | 3-base equal 1/3 | 50,481.36 | 4,938.62 | +4,173 | regression (~3.1 bands) |
| B | 3-base inverse-OOF-MAE | 50,209.91 | 4,935.19 | +3,902 | regression; tied with lane A |
| C | XGB+HGB equal (drop RF) | **49,123.80** | 4,956.96 | +2,816 | regression; noise-aware improvement over lane A |

## Key findings

1. **Weighting mechanism is not the bottleneck.** Lane A vs lane B tied within noise (-271). Inverse-OOF-MAE weights came out near-equal (~0.36/0.32/0.32) because the three bases have similar MAEs in magnitude.
2. **Dropping the weakest base is the real lift.** Lane C (XGB+HGB only) beat lane A by -1,358 with noise-aware significance.
3. **Structural ceiling identified.** Two-base linear blend ceiling ≈ `0.5*MAE_strongest + 0.5*MAE_second` ≈ `0.5*46.3k + 0.5*52k = 49.15k` — exactly where lane C landed. To beat v7 by linear averaging, we'd need a base that is itself below v7. None exists in the family roster.

## What was NOT tried

- Larger XGB capacity in the blend (e.g., full v7 with `n_est=8000` + per-type sub-models). Pursued in `blend_v2_v7_hgb` (also parked).
- Non-tree diversity bases (e.g., linear robust, quantile GBR). Different inductive bias might yield uncorrelated errors.

## Next directions worth trying in a fresh session

- A blend whose weakest base is ≤ v7's MAE — would require finding/training such a base first.
- Stacked meta-learner with proper inner CV (5-fold OOF preds + Ridge meta) — more rigorous than the OOF-MAE heuristic but expensive.
- Residual stacking with a strong diversity base (NOT HGB on log-target, since blend_v2_v7_hgb showed that fails).
