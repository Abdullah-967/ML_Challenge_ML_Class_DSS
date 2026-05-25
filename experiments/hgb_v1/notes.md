# hgb_v1 Notes

## Status

**Deepen 8/10–15 complete.** Family best at **49,035.15 ± 4,879.42** (iter7, `iter6_anchor_plus_transfer4`). Cleared the listed HGB iter22 global-champion baseline (~50,907) by ~1,872 directionally and ~1,326 with noise-aware significance.

Did NOT reach v7-promoted (46,308 seed=42 / 46,770 2-seed mean). Gap to v7: **2,727 MAE**.

## Family premise

`HistGradientBoostingRegressor` is the listed global champion class in `CLAUDE.md` (HGB iter22 at ~50,907) but had no MFM workspace before this family. The full hyperparameter axis was unmapped. Test whether a properly-tuned HGB on v7-style features can match or beat XGB v7.

## Best recipe (iter7 family best, run_id `20260519-011322-deepen-iter6_anchor_plus_transfer4`)

- **Estimator:** HGB with `loss=absolute_error`, `max_iter=833`, `learning_rate=0.03`, `max_leaf_nodes=127`, `min_samples_leaf=20`, `l2_regularization=0.1`, native categoricals via boolean mask, log1p target.
- **Per-type sub-models:** top-15 property types (`min_count=200`), each fit on its type's slice with same hyperparams; blend `0.6*global + 0.4*sub_model` for rows of that type, global-only for sparse types.
- **Features:**
  - 30 raw numerics from v7 (areas, counts, `date_ordinal`)
  - 6 native categoricals: `property_type`, `commune_first`, `cadastral_first`, `transaction_type`, `dept_code`, `region_code`
  - `commune_target_enc` (fold-safe target encoding with smooth=10)
  - 4 transfer features (`n_transferred`, `n_parcels_kept`, `transfer_overlap_ratio`, `is_no_transfer`) from `parcel_ids` vs `transferred_parcel_ids` set arithmetic
  - **Dropped:** v7's 6 derived ratios + `built_rel_type` (smoke proved decorative; HGB recovers ratio signal internally)

## Smoke + deepen trajectory

| Iter | Knob | cv_mae | Δ cumulative vs lane C | Notes |
|------|------|--------|-------------------------|-------|
| smoke A | full v7 features | 49,877.56 | — | establishes baseline, beats HGB iter22 directionally |
| smoke B | numeric only | 57,035.37 | — | confirms (cats+ratios) carry +7,158 MAE of signal |
| smoke C | num + cats (drop ratios) | 49,952.59 | 0 (anchor) | Occam pick: cats are load-bearing, ratios decorative |
| 1 | leaves 63→127 | 49,679.70 | -273 | first lift |
| 2 | leaves 127→255 | 49,721.14 | -231 | leaves saturated near 127 |
| 3 | lr+iter pair 0.03/833 | 49,580.77 | -372 | cap-axis: small drift |
| 4 | per-type sub-models k=15 | 49,157.82 | **-795** | architectural pivot, biggest single lift |
| 5 | blend 0.3→0.4 | 49,124.76 | -828 | blend axis flat |
| 6 | + commune target enc | 49,104.25 | -848 | HGB recovers from cats anyway |
| 7 | + 4 transfer features | **49,035.15** | **-917** | family best |
| 8 | top-2 sub-models leaves=255 | 49,035.71 | -917 | per-type heterogeneity flat |

## Key findings

1. **HGB cleared the listed iter22 champion (~50,907) on the very first run** with v7-style features. The MFM workflow's HGB best (49,035) noise-aware beats it.
2. **Cats are load-bearing.** Numeric-only HGB at 57,035 is +7,158 MAE worse. The 6 native cats (especially commune/cadastral) carry essentially all of the feature-group signal.
3. **Ratios are decorative.** HGB recovers them internally via tree splits — explicit derived ratios add no measurable signal.
4. **Per-type sub-models gave the only big lift** (-423 single-knob). All other knobs (hyperparameters, target encoding, transfer features, per-type heterogeneity) tied within noise individually but cumulatively drifted -494 below the per-type anchor.
5. **HGB hyperparameters saturate fast.** Same pattern as XGB v8 tune: every cap-axis knob ties within noise.
6. **The 2.7k gap to v7 is structural for HGB.** Eight deepen iters produced -917 cumulative drift; closing the remaining ~2k would require ~30 more iters of similar drift, with shrinking per-iter gain.

## What was NOT tried (worth a fresh session)

- **n_est=2000+ with `early_stopping=True`** on a held-out validation slice — current runs use fixed `max_iter=833`. Larger capacity with proper early stopping might lift another ~50-100.
- **Per-type lr heterogeneity** (top-2 use lr=0.02): the v12 path. iter8 tested leaves heterogeneity (null); per-type lr is the next single knob.
- **Interaction features** (e.g., `property_type × num_apt_rooms`, `commune_first × date_ordinal`): max_leaf_nodes=127 caps tree depth ~7, limiting native interaction learning.
- **`min_samples_leaf` and `l2_regularization` sweep** — likely tied but uncovered, would close the deepen stage formally.
- **A second confirm seed (`random_state=2026`)** for iter7 — needed before any promotion report.

## Decision

Family best (iter7 at 49,035) is documented and reproducible. Park at this iter pending either:
- Further deepens with the untried knobs above (modest gains expected, no path to v7).
- A confirm seed=2026 + promotable-candidate report (will park as runner-up to v7 but documents the HGB best in this workflow).

The session-level recommendation is to accept v7 as the global winner and treat hgb_v1 iter7 as a strong runner-up.
