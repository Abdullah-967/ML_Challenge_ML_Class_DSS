# xgboost_v12 Notes

## Status

**PARKED (confirmed within-noise variant).** Stages: smoke=3, deepen=15, confirm=2.

## Family premise

Beat xgboost_v7 promoted (2-seed mean **46,770.55**) by far via a pure-XGBoost
direction (user-directed: "double down on xgboost"). Anchor: v7 promoted
recipe (top-15 per-type sub-models, n_estimators=8000, lr=0.05, max_depth=6,
mcw=5, subsample=0.8, colsample=0.6, blend=0.3, log1p target).

## Best Result (parked, not promoted)

- recipe: per-type heterogeneity stack on top-4 property_types
  (UNE MAISON, UN APPARTEMENT, TERRAIN DE TYPE TERRE ET PRE, TERRAIN DE TYPE TAB)
  with depth=7, BLEND=0.4, lr=0.04, subsample=0.9, colsample_bytree=0.7, gamma=0.5
- seed=42 cv_mae: **46,228.37 ± 5,738.06** (`20260519-012412-deepen-v7_anchor_full_stack_top4`, iter14)
- seed=2026 cv_mae: **47,201.91 ± 3,105.25** (`20260519-020504-deepen-v12_iter14_confirm_seed2026`)
- 2-seed mean: **46,715.14**
- delta vs v7 2-seed mean: **−55.41**
- runtime: ~18–20 min per CV at full v7 capacity

## Decision: PARK (NOT promoted)

Noise-aware significance:
- seed=42 pooled_std ~5749, noise_band ~1437
- seed=2026 pooled_std ~3078, noise_band ~770
- |2-seed mean delta| = 55 << either noise band → **tie_within_noise**

Per CLAUDE.md and `search_policy.md`: "A within-noise tie versus the global
champion is not grounds for promotion to global champion." User's "by far"
target (~−2,200 vs v7) is **not met** — v12 lift is ~1/40 of the target.

**xgboost_v7 remains the global champion.** v12 is logged as a confirmed
within-noise directional improvement, usable as a runner-up or blend candidate.

## What we learned

### Smoke (3/3, A=tie / B=catastrophic regression / C=regression)

- **Lane A** (per-type depth=7 for top-2): tied at 46,301.57 (−6 vs v7). No
  signal from depth heterogeneity alone, but established the "kept" lane.
- **Lane B** (objective change reg:squarederror on log1p): catastrophic
  divergence on 2 of 5 folds, cv_mae 235M. L1 (absoluteerror) is load-bearing
  on log1p target at n_est=8000. Original pseudo-Huber probe also crashed
  (huber_slope=1.0 mismatch with log1p residual scale). **Objective axis dead.**
- **Lane C** (capacity_pair lr=0.025 + n_est=16000): regressed +1,856 vs v7
  anchor. Doubling capacity at half lr is meaningfully worse than v7's
  lr=0.05/n_est=8000. **Capacity axis exhausted in both directions** (v8 iter1
  also regressed at lr=0.03 alone).

### Deepen (15/15, 7 lifted / 5 tied / 3 regressed)

Per-type heterogeneity hypothesis confirmed on the v7 anchor:

| Iter | Knob (relative to anchor stack) | cv_mae seed=42 | Δ vs prior best |
|---|---|---:|---:|
| 1  | depth=7 extended to top-3            | 46,311.74 | tied |
| 2  | depth=8 for top-2 (vs 7)             | 46,301.07 | tied |
| 3  | + BLEND=0.5 for top-2                | 46,292.75 | **−8** |
| 4  | BLEND=0.7 for top-2                  | 46,362.88 | regression |
| **5** | + **BLEND=0.4 for top-2**         | **46,287.60** | **−5** (best so far) |
| **6** | + **lr=0.04 for top-2**           | **46,277.64** | **−10** |
| 7  | + n_est=10000 for top-2              | 46,283.93 | tie-back |
| 8  | + mcw=3 for top-2                    | 46,294.55 | regression |
| **9** | + **subsample=0.9 for top-2**     | **46,260.05** | **−18** |
| **10** | + **colsample_bytree=0.7 for top-2** | **46,251.84** | **−8** |
| 11 | + reg_lambda=0.5 for top-2           | 46,270.93 | regression |
| **12** | + **gamma=0.5 for top-2**        | **46,248.97** | **−3** |
| **13** | + **stack extended to top-3**     | **46,230.02** | **−19** |
| 14 | stack extended to top-4              | 46,228.37 | marginal tie |
| 15 | lr=0.035 for top-4                   | 46,274.94 | regression |

Lifting knobs: BLEND=0.4, lr=0.04, subsample=0.9, colsample=0.7, gamma=0.5,
top-3 coverage. Non-lifting: depth=8, top-4 coverage, n_est=10000, mcw=3,
reg_lambda=0.5, lr=0.035, BLEND=0.7.

### Confirm (2/2 seeds, both within noise)

- iter10 recipe: seed=42 46,251.84 / seed=2026 47,186.56 → mean 46,719.20 (−51.35)
- iter14 recipe: seed=42 46,228.37 / seed=2026 47,201.91 → mean 46,715.14 (−55.41)

Both confirmed but within-noise on both individual seeds and on the 2-seed
mean. iter14 is the absolute family best; iter10 has cleaner seed agreement.

## Methodological Findings

1. **Per-type hyperparameter heterogeneity is a real axis** at the v7 anchor.
   6 of 11 untested knobs lifted single-seed cv_mae. The cumulative seed=42
   lift was ~−80 over 7 stacked knobs. But seed=2026 lift was only ~−31,
   meaning seed=42 fold luck inflated the apparent gain.
2. **Coverage saturates at top-3.** Extending the stack to top-4 added 0
   measurable lift; top-3 (covering ~68% of training data) is the local
   optimum on the coverage axis.
3. **All lifting knobs sit at the volume-rich types only.** The mechanism is
   not "deeper trees globally" but "more capacity / less regularization
   specifically on UNE MAISON + UN APPARTEMENT + TERRAIN DE TYPE TERRE ET PRE".
4. **The plateau is real.** Pure-XGB on the v7 anchor cannot lift "by far"
   (~−2,200 target). Stacking 7 single-knob heterogeneity improvements over
   15 deepen iterations buys ~−55 on the 2-seed mean — 1/40 of the requested
   margin. The plateau is structural, not procedural.

## Artifacts

- `experiments/xgboost_v12/best_experiment.py` — iter14 recipe (family best)
- `experiments/xgboost_v12/iteration_log.md` — 17 reflected runs with
  observation / comparison / significance / next_hypothesis per entry
- `experiments/xgboost_v12/results.tsv` — structured run history
- `experiments/xgboost_v12/runs/*/experiment.py` — frozen recipe per run
- no v12 prediction artifacts — v12 stays parked and accepted artifacts remain
  package-local to the global champion

## Recommended Next Action

If further MAE improvement is required, pure-XGB direction is exhausted on
the v7 anchor. The unattempted directions documented in v5/v7/v8 notes are:

1. **Cross-family OOF stacking** (v7 + HGB-log1p + RF + linear meta-learner).
   Diverse-bias models would contribute orthogonal signal that the per-type
   XGB stacking cannot replicate.
2. **External signal ingestion** (e.g., INSEE commune-level price index).
   Brings information not in `dataset/`.
3. **A fundamentally different model class** (deep tabular nets,
   AutoML stacking) explored as a fresh family.

None of these are pure-XGB. If the user re-enables those directions, a
new family (`xgboost_v13_blend` or similar) is the appropriate next step.
