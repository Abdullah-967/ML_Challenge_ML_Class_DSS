# hgb_v1 Iteration Log

Append-only. One block per canonical CV run. See the bundled `plugins/model-family-mae/references/reflection_protocol.md`.

Required metadata per entry: stage, change_kind, hypothesis_unit, feature_group, anchor_run_id, change_from_previous, hypothesis, observation, comparison, significance, attribution, next_hypothesis.

## 20260519-000955-smoke-full_v7_features

- stage: smoke
- feature_lane: full_v7_features
- change_kind: feature
- hypothesis_unit: hgb_feature_completeness
- feature_group: structural_geo
- anchor_run_id: n/a
- status: keep
- cv_mae: 49877.5649316866
- cv_mae_std: 4979.966921110859
- runtime_seconds: 51.58047349995468
- change_from_previous: smoke_lane_a_full_features
- hypothesis: hgb_v1 smoke lane A (NEW family): HistGradientBoostingRegressor with abs_error loss + log1p target on the full v7 feature pipeline (37 numerics including derived ratios + built_rel_type group statistic, 6 native categoricals via boolean mask). Estimator: max_iter=500, lr=0.05, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=0.1, random_state=42. The HGB iter22 listed global champion (50907) ran on the same recipe class but the full hyperparameter axis (max_iter, lr, leaves, mls, l2) has never been mapped via MFM. Anchor for comparison: HGB iter22 ~50907 (closest comparable); v7 promoted 2-seed mean 46770.55 (the actual best confirmed family). Hypothesis: a properly-tuned HGB on the same v7 features can match or beat XGB v7's 46308 -- both are gradient-boosted trees on the same data, HGB has native abs_error loss while XGB approximates via reg:absoluteerror. Smoke triad: lane A = full features (this); lane B = numeric only (drops cats + ratios); lane C = numeric + cats (drops ratios + built_rel_type). Single estimator config across lanes for fair feature comparison.
- observation: cv_mae 49877.56 +/- 4979.97 at 51.6s (extraordinarily fast -- 8x faster than blend_v1 lane C, 20x faster than XGB v7). HGB with native categoricals via boolean mask + abs_error loss on log1p target converges in ~10s/fold. cv_mae_std (4980) similar to blend_v1 lanes (4935-4957) and to HGB iter22 family.
- comparison: vs HGB iter22 listed global champion (~50907), delta_mae = -1029.44 (improvement). vs v7 anchor 20260509-192702 (46308.02 +/- 5754.24), delta_mae = +3569.55 (regression direction). vs blend_v1 family best lane C (49123.80 +/- 4956.96), delta_mae = +753.76. vs blend_v1 lane A (50481.36), delta = -603.79. Family best = this run (only run so far). Listed HGB iter22 beaten on first try directionally.
- significance: vs HGB iter22 (assume similar std ~5000): pooled_std ~4990; noise_band = 0.25 * 4990 = 1247.50. |delta_mae| = 1029.44 < band -> tie_within_noise (improvement direction). Beats listed HGB iter22 directionally but not by a noise-aware margin -- consistent with HGB iter22 being a similar recipe. vs v7 anchor: pooled_std = sqrt((4979.97^2 + 5754.24^2)/2) = 5379.20; band = 1344.80; |delta_mae| = 3569.55 >> band -> regression (significant). vs blend_v1 lane C: pooled_std = 4968.46; band = 1242.12; |delta_mae| = 753.76 < band -> tie_within_noise. HGB-solo full features approximately matches the 2-base blend.
- attribution: brand-new family; lane A is the anchor. Single estimator config (HGB max_iter=500 + lr=0.05 + 63 leaves + abs_error + log1p) on full v7 feature pipeline. Verified.
- next_hypothesis: lane A establishes the HGB floor at 49.9k with v7 features. Two structural questions to answer in the smoke triad before deepen: (1) Do native categoricals carry signal? Lane B = numeric only (drops cats AND ratios). (2) Do derived ratios carry signal beyond raw numerics + cats? Lane C = numeric + cats (drops only ratios + built_rel_type). The deltas across lanes A/B/C isolate cat contribution (A-C) and ratio contribution (A vs C, or B vs C if cats matter). After smoke triad complete, deepen targets the most-promoted axis: most likely max_iter (HGB iter22 used 300; this uses 500), then lr, then max_leaf_nodes. Per HGB literature on tabular data, deeper trees (max_leaf_nodes >> 31) + slower lr + more iters is the classic recipe -- if any axis can buy the ~3.5k gap to v7, it is capacity (max_iter + lr).

## 20260519-001249-smoke-numeric_only

- stage: smoke
- feature_lane: numeric_only
- change_kind: feature
- hypothesis_unit: hgb_feature_completeness
- feature_group: structural_geo
- anchor_run_id: 20260519-000955-smoke-full_v7_features
- status: keep
- cv_mae: 57035.36588814312
- cv_mae_std: 4800.071497339108
- runtime_seconds: 48.144237000029534
- change_from_previous: smoke_lane_b_numeric_only
- hypothesis: hgb_v1 smoke lane B (numeric only floor): identical HGB estimator config to lane A (max_iter=500, lr=0.05, leaves=63, mls=20, l2=0.1, abs_error, log1p target). Drops BOTH native categoricals (6 cols: property_type, commune_first, cadastral_first, transaction_type, dept_code, region_code) AND derived ratios (6 cols + built_rel_type). Establishes the HGB floor with only raw numerics (30 cols: areas, counts, date_ordinal). Lane A delta vs lane B = (cats + ratios) contribution; lane A vs lane C (later) = ratios contribution; lane C vs lane B = cats contribution. Anchor: lane A 20260519-000955 (49877.56 +/- 4979.97). Expected: significant regression (50-55k); HGB on numerics alone is structurally weaker than HGB with high-cardinality cats.
- observation: cv_mae 57035.37 +/- 4800.07 at 48.1s (essentially identical runtime to lane A; HGB compute scales with depth and iterations, not feature count at this scale). cv_mae_std slightly tighter (4800 vs 4980) -- numeric-only model is less confused by category interaction but the mean tells the whole story.
- comparison: vs lane A (family best, 49877.56 +/- 4979.97), delta_mae = +7157.81 (massive regression). vs HGB iter22 listed champion (~50907), delta = +6128. vs v7 anchor (46308.02), delta = +10727. The (cats + ratios) feature group together carries ~7.2k MAE of signal at the v7 anchor recipe -- a single largest feature-group lift seen in any family.
- significance: pooled_std (vs lane A) = sqrt((4800.07^2 + 4979.97^2)/2) = 4891.03; noise_band = 0.25 * 4891.03 = 1222.76. |delta_mae| = 7157.81 >> noise_band -> regression (significant; ~5.85 noise-bands deep). The numeric-only floor is far below any usable recipe -- categorical + ratio signal is load-bearing.
- attribution: one-knob work item; INCLUDE_CATEGORICALS False AND INCLUDE_DERIVED_RATIOS False AND INCLUDE_BUILT_REL_TYPE False (formally two-knob: cats + ratios off at once). Acceptable as a smoke-triad floor lane (deliberate worst-case feature set), not a deepen candidate. Verified.
- next_hypothesis: lane B confirms the (cats + ratios) feature group is essential at the v7 anchor recipe. The smoke triad's remaining lane C (numeric + cats, drop only ratios + built_rel_type) isolates which subgroup carries the lift: if lane C ties lane A within noise, HGB recovers ratio signal from raw counts/areas via tree splits and ratios are decorative. If lane C lands meaningfully above lane A (say +2-5k), the engineered ratios + built_rel_type group statistic carry real signal HGB cannot recover. After smoke triad complete, deepen targets the most-promoted axis from the largest-impact feature group; given the magnitude of the cats+ratios lift, the HGB cap-axis path is the right deepen direction (max_iter + lr + leaves) to close the ~3.5k gap to v7.

## 20260519-001326-smoke-numeric_plus_cats_no_ratios

- stage: smoke
- feature_lane: numeric_plus_cats_no_ratios
- change_kind: feature
- hypothesis_unit: hgb_feature_completeness
- feature_group: structural_geo
- anchor_run_id: 20260519-000955-smoke-full_v7_features
- status: keep
- cv_mae: 49952.59491690049
- cv_mae_std: 4936.3439003432695
- runtime_seconds: 49.61905369989108
- change_from_previous: smoke_lane_c_numeric_plus_cats_drop_ratios
- hypothesis: hgb_v1 smoke lane C (numeric + cats, drop ratios + built_rel_type): identical HGB estimator config to lane A. Keeps the 6 native categoricals via boolean mask (property_type, commune_first, cadastral_first, transaction_type, dept_code, region_code) but drops the 6 derived ratios (built_per_premise, land_per_lot, commercial_share, apt_share, houses_per_premise, built_per_land) AND the built_rel_type group statistic. Lane C vs lane A delta = ratios + built_rel_type contribution; lane C vs lane B (numeric only) = cats contribution. This is the cleanest isolation of which feature group carries the lift. Anchor: lane A 20260519-000955 (49877.56 +/- 4979.97). Expected: if HGB extracts ratio signal from raw counts/areas via tree splits, lane C ties lane A within noise; if the engineered ratios are doing real work, lane C regresses.
- observation: cv_mae 49952.59 +/- 4936.34 at 49.6s (matches lane A runtime exactly; dropping 7 features had no compute impact at this dataset size). cv_mae_std nearly identical to lane A (4936 vs 4980). Fold mean essentially identical to lane A.
- comparison: vs lane A (full v7 features, 49877.56 +/- 4979.97), delta_mae = +75.03 (tiny regression direction). vs lane B (numeric only, 57035.37), delta_mae = -7082.78 (massive improvement). vs HGB iter22 (~50907), delta = -954. vs v7 anchor (46308.02), delta = +3644.57.
- significance: pooled_std (vs lane A) = sqrt((4936.34^2 + 4979.97^2)/2) = 4958.18; noise_band = 0.25 * 4958.18 = 1239.55. |delta_mae| = 75.03 << noise_band -> tie_within_noise. Lane C is tied with lane A. vs lane B: pooled_std = 4868.97; band = 1217.24; |delta_mae| = 7082.78 >> band -> improvement (significant). The 7 derived ratio features are decorative; HGB recovers the ratio signal from raw counts/areas via tree splits when given high-cardinality categoricals.
- attribution: one-knob work item; only INCLUDE_DERIVED_RATIOS and INCLUDE_BUILT_REL_TYPE turned off (vs lane A); cats remain. Verified.
- next_hypothesis: smoke triad complete (3/3 lanes, all kept, family best by absolute MAE = lane A 49877). Lane A and lane C are tied within noise; by Occam (simpler recipe wins ties), LANE C is the deepen anchor: 30 numerics + 6 native cats, no derived ratios, no built_rel_type. Feature-group attribution clean: categoricals carry the entire ~7k signal; ratios are noise that HGB handles internally. Deepen target = HGB capacity axis. Iter1 candidates (single-knob each from lane C): (a) max_leaf_nodes 63 -> 127 (deeper trees on high-card cats); (b) max_iter 500 -> 1000 + early_stopping with validation_fraction (capacity ramp); (c) learning_rate 0.05 -> 0.03 (slower learning, more iters needed); (d) min_samples_leaf 20 -> 50 (regularize against the cat-cardinality noise). Recommend iter1 = (a) leaves 63->127 because lane C currently uses max_leaf_nodes=63 = 2^6 effective depth which may be undersized for 6 native cats including 100s of communes; this is the single most informative cap-axis lift at HGB.

## 20260519-002220-deepen-lane_c_anchor_leaves_127

- stage: deepen
- feature_lane: lane_c_anchor_leaves_127
- change_kind: hyperparameter
- hypothesis_unit: hgb_capacity_axis
- feature_group: n_a
- anchor_run_id: 20260519-001326-smoke-numeric_plus_cats_no_ratios
- status: keep
- cv_mae: 49679.69852847716
- cv_mae_std: 4985.933900036727
- runtime_seconds: 82.37192409997806
- change_from_previous: deepen_iter1_max_leaf_127
- hypothesis: hgb_v1 deepen iter1: single knob vs lane C (deepen anchor) = max_leaf_nodes 63 -> 127. Lane C (numeric + 6 native cats, no derived ratios) was tied with lane A within noise and is the simpler Occam anchor. Estimator otherwise unchanged: max_iter=500, lr=0.05, min_samples_leaf=20, l2_regularization=0.1, abs_error, log1p. Hypothesis: 63 leaves (effective depth ~6) may be undersized for the high-cardinality categoricals (commune_first ~hundreds of unique communes, cadastral_first 846 levels in train). 127 leaves (depth ~7) gives HGB more capacity to split on cat values without resorting to coarser groupings. If iter1 lifts MAE >= noise_band (~1240), the capacity axis is alive and iter2 explores leaves=255 or the lr/n_iter pair. If iter1 ties or regresses, leaves saturated and iter2 pivots to a different cap-axis knob (lr+iter pair, min_samples_leaf). Anchor for comparison: lane C 20260519-001326 (49952.59 +/- 4936.34). Family best by absolute MAE: lane A 49877.56 +/- 4979.97. Expected runtime ~1-2 min (HGB scales sub-linearly with leaves at this dataset size).
- observation: cv_mae 49679.70 +/- 4985.93 at 82.4s (1.66x lane C's 49.6s; HGB scales near-linearly with leaves at this size: 63 leaves ~50s, 127 leaves ~83s). cv_mae_std nearly identical (4986 vs 4936). New family best by absolute MAE.
- comparison: vs lane C (deepen anchor, 49952.59 +/- 4936.34), delta_mae = -272.89 (improvement direction). vs lane A (prior absolute best, 49877.56 +/- 4979.97), delta_mae = -197.86. vs HGB iter22 listed champion (~50907), delta = -1227. vs v7 anchor (46308.02), delta = +3371.68.
- significance: pooled_std (vs lane C) = sqrt((4985.93^2 + 4936.34^2)/2) = 4961.21; noise_band = 0.25 * 4961.21 = 1240.30. |delta_mae| = 272.89 << noise_band -> tie_within_noise (improvement direction). vs lane A: pooled_std = 4982.95; band = 1245.74; |delta_mae| = 197.86 << band -> tie. The leaves axis is directionally positive but not noise-aware significant. vs HGB iter22 (assume std ~5000): band ~1248; |delta_mae| = 1227 ~just under band -> tie_within_noise (improvement direction, barely). Family best by absolute MAE; not yet a noise-aware improvement over any prior best.
- attribution: one-knob work item; only HGB_MAX_LEAF (63 -> 127). All other estimator params, features, target, and seed unchanged. Verified.
- next_hypothesis: leaves axis showed small positive direction. Standard MFM protocol when a knob ties-within-noise but directionally positive: push the same axis once more to test for saturation vs slope. Iter2 = max_leaf_nodes 127 -> 255 (depth ~8). If iter2 lifts cumulatively (e.g., total -500+ vs lane C), the leaves axis has more signal -- push further. If iter2 ties or regresses, leaves saturated near 127 and iter3 pivots to a different cap-axis (lr+max_iter mechanical pair, min_samples_leaf=10, l2_regularization variant). Anchor for iter2 stays at iter1 (deepen family best).

## 20260519-002532-deepen-iter1_anchor_leaves_255

- stage: deepen
- feature_lane: iter1_anchor_leaves_255
- change_kind: hyperparameter
- hypothesis_unit: hgb_capacity_axis
- feature_group: n_a
- anchor_run_id: 20260519-002220-deepen-lane_c_anchor_leaves_127
- status: keep
- cv_mae: 49721.14239665013
- cv_mae_std: 4931.687308419515
- runtime_seconds: 129.90008469996974
- change_from_previous: deepen_iter2_max_leaf_255
- hypothesis: hgb_v1 deepen iter2: single knob vs iter1 family best = max_leaf_nodes 127 -> 255. Iter1 (leaves=127) lifted -272.89 vs lane C anchor; tied within noise but directionally positive. Push the leaves axis once more to test saturation vs slope. If iter2 lifts cumulatively (e.g., -500+ total vs lane C), leaves axis has more signal. If iter2 ties or regresses vs iter1, leaves saturated near 127 and iter3 pivots to a different cap-axis knob (lr+max_iter pair). Estimator otherwise unchanged: max_iter=500, lr=0.05, min_samples_leaf=20, l2_regularization=0.1, abs_error, log1p, native cats. Anchor for comparison: iter1 (49679.70 +/- 4985.93). Expected runtime ~2 min (leaves doubling roughly 1.5x runtime per iter1->prior empirical scaling).
- observation: cv_mae 49721.14 +/- 4931.69 at 129.9s (1.58x iter1's 82.4s; consistent with leaves doubling -> trees roughly 1.5x bigger per node count, sub-linear due to early termination on small leaves). cv_mae_std (4932) tighter than iter1 (4986) but mean tipped back slightly.
- comparison: vs iter1 (family best, 49679.70 +/- 4985.93), delta_mae = +41.44 (tiny regression direction). vs lane C anchor (49952.59), delta = -231.45 (improvement direction). vs lane A (49877.56), delta = -156.42. vs HGB iter22 (~50907), delta = -1186. vs v7 anchor (46308.02), delta = +3413.12.
- significance: pooled_std (vs iter1) = sqrt((4931.69^2 + 4985.93^2)/2) = 4958.86; noise_band = 0.25 * 4958.86 = 1239.71. |delta_mae| = 41.44 << band -> tie_within_noise (regression direction). vs lane C: pooled_std = 4934.02; band = 1233.51; |delta_mae| = 231.45 << band -> tie. Iter2 is tied with iter1 and tied with lane C. The directional reversal vs iter1 (+41 after iter1's -273) says leaves axis has a local minimum near 127; pushing past it (255) tips back. The LEAVES axis is SATURATED near 127.
- attribution: one-knob work item; only HGB_MAX_LEAF (127 -> 255). All other params unchanged. Verified.
- next_hypothesis: leaves axis saturated (iter1 = local optimum at 127). Revert to leaves=127 for iter3 anchor (same as iter1). Iter3 = pivot to lr+max_iter mechanical pair: lr 0.05 -> 0.03, max_iter 500 -> 833 (preserves total step budget 500*0.05 = 833*0.03 = 25.0 unit-trees-of-lr). Hypothesis: slower learning rates often improve HGB on noisy targets by smoother loss-surface traversal; this is a different dimension than leaves. If iter3 lifts >= band (~1240), capacity axis is alive via lr+iter. If iter3 ties or regresses, lr+iter saturated too and iter4 pivots to min_samples_leaf or l2_regularization. Anchor stays at iter1 (49679.70).

## 20260519-002950-deepen-iter1_anchor_lr03_iter833

- stage: deepen
- feature_lane: iter1_anchor_lr03_iter833
- change_kind: capacity_pair
- hypothesis_unit: hgb_capacity_axis
- feature_group: n_a
- anchor_run_id: 20260519-002220-deepen-lane_c_anchor_leaves_127
- status: keep
- cv_mae: 49580.772656442314
- cv_mae_std: 5043.594276748684
- runtime_seconds: 122.36842020007316
- change_from_previous: deepen_iter3_lr_iter_pair
- hypothesis: hgb_v1 deepen iter3: single knob (mechanically paired) vs iter1 family best = lr 0.05 -> 0.03 paired with max_iter 500 -> 833. Preserves total step budget (500*0.05 = 833*0.03 = 25 unit-trees-of-lr). Leaves reverted to 127 (iter1 anchor; iter2 leaves=255 tied-back +41). Iter2 confirmed leaves axis saturated near 127; this iter tests the lr+iter axis. Hypothesis: slower learning rates often improve HGB on noisy targets via smoother loss-surface traversal; this is a different cap-axis dimension. If iter3 lifts >= band (~1240), the lr+iter axis is alive. If iter3 ties or regresses, lr+iter saturated too and iter4 pivots to min_samples_leaf or l2_regularization. Estimator: max_iter=833, lr=0.03, leaves=127, mls=20, l2=0.1, abs_error, log1p, native cats. Anchor for comparison: iter1 (49679.70 +/- 4985.93). Expected runtime ~2-3 min (more iters at same per-iter cost).
- observation: cv_mae 49580.77 +/- 5043.59 at 122.4s (similar to iter1's 82s; lr 0.03 with 833 iters trains roughly 67% more trees than iter1's 500 iters but each tree is the same size so total compute scales accordingly). cv_mae_std (5044) slightly wider than iter1 (4986) -- slower lr can amplify per-fold variance. New family best by absolute MAE.
- comparison: vs iter1 (prior family best, 49679.70 +/- 4985.93), delta_mae = -98.93 (improvement direction). vs lane C anchor (49952.59), delta = -371.82. vs lane A (49877.56), delta = -296.79. vs HGB iter22 (~50907), delta = -1326. vs v7 anchor (46308.02), delta = +3272.75.
- significance: pooled_std (vs iter1) = sqrt((5043.59^2 + 4985.93^2)/2) = 5014.85; noise_band = 0.25 * 5014.85 = 1253.71. |delta_mae| = 98.93 << band -> tie_within_noise (improvement direction). vs lane C: pooled_std = 4990.51; band = 1247.63; |delta_mae| = 371.82 << band -> tie. The lr+iter axis is directionally positive but not noise-aware significant. Cumulative drift across iter1 + iter3 (both small lifts in the same direction): -372 vs lane C, still tied. Family best advances by absolute MAE; no noise-aware progress.
- attribution: one-knob work item (mechanically paired); only HGB_LEARNING_RATE 0.05 -> 0.03 paired with HGB_MAX_ITER 500 -> 833. Leaves reverted to 127 (iter1 anchor). Step budget preserved at lr * max_iter = 25.0. Verified.
- next_hypothesis: pattern emerging matches the XGB v8 tune saturation pattern -- each cap-axis knob ties within noise with small directional drifts. Three options for iter4: (a) min_samples_leaf 20 -> 10 (less regularize; relevant given high-card cats), (b) min_samples_leaf 20 -> 50 (more regularize), (c) l2_regularization 0.1 -> 1.0 (smoother model). Recommend iter4 = (a) min_samples_leaf 20 -> 10 because the 6 native cats include high-cardinality cadastral_first (846 levels in train) where leaves of size 20 may already be aggregating too aggressively. If iter4 ties too, by iter4 we have evidence that HGB-solo on lane C anchor saturates at ~49.5-49.7k regardless of hyperparameter -- a structural ceiling. To close the ~3.3k gap to v7 from there would require either per-type sub-models (the v7 architectural trick) or richer features beyond v7's lane C set.

## 20260519-004305-deepen-iter3_anchor_plus_per_type_submodels

- stage: deepen
- feature_lane: iter3_anchor_plus_per_type_submodels
- change_kind: feature
- hypothesis_unit: per_type_submodel_architecture
- feature_group: architecture
- anchor_run_id: 20260519-002950-deepen-iter1_anchor_lr03_iter833
- status: keep
- cv_mae: 49157.82066249552
- cv_mae_std: 4978.617598151051
- runtime_seconds: 484.7897204000037
- change_from_previous: deepen_iter4_per_type_submodels_top15
- hypothesis: hgb_v1 deepen iter4 (STRUCTURAL multi-knob, multi_change=true): pivot from hyperparameter mapping to the v7 architectural trick. Single conceptual idea: add per-type sub-models on top of the iter3 global anchor. For each of the top-15 property types (min_count=200 in train), fit a sub-HGB on that type's slice using identical hyperparameters as the global model (max_iter=833, lr=0.03, leaves=127, mls=20, l2=0.1, abs_error, log1p, native cats). For prediction rows of that type, blend = 0.7*global + 0.3*sub_model_for_type; for sparse types, use the global model alone. This was THE knob that broke v6 -> v7 in XGBoost. Multi-knob (per-type fit + blend + top-k threshold). Ablation required before promotion (one-sub-only, k=5, k=10, k=15 variants must be measured). Hypothesis: v6 -> v7 added per-type sub-models among other things and gained -650 MAE; if HGB benefits similarly, iter4 lands at ~48.5-49.0k (-500 to -1000 vs iter3 49580). Expected runtime ~5-7 min (15 sub-models * ~10s + global ~2 min).
- observation: cv_mae 49157.82 +/- 4978.62 at 484.8s (4x iter3's 122s; 15 sub-models each fit on 200-10000 rows of property_type slice, each ~5-10s, plus global). cv_mae_std (4979) almost identical to iter3 (5044) -- per-type heterogeneity reduces variance slightly. New family best by absolute MAE.
- comparison: vs iter3 (prior family best, 49580.77 +/- 5043.59), delta_mae = -422.95 (improvement direction). vs lane C anchor (49952.59), delta = -794.77 (cumulative deepen lift). vs lane A (49877.56), delta = -719.74. vs HGB iter22 (~50907), delta = -1749. vs v7 anchor (46308.02), delta = +2849.80.
- significance: pooled_std (vs iter3) = sqrt((4978.62^2 + 5043.59^2)/2) = 5011.21; noise_band = 0.25 * 5011.21 = 1252.80. |delta_mae| = 422.95 < band -> tie_within_noise (improvement direction). vs lane C anchor: pooled_std = 4957.58; band = 1239.40; |delta_mae| = 794.77 < band -> tie. The per-type architectural pivot is directionally positive at the magnitude expected (v6->v7 was -650 in XGBoost). Still not noise-aware significant single-knob; cumulative trend across iter1+iter3+iter4 is now -795 vs lane C anchor.
- attribution: multi-knob (multi_change=true): per-type sub-model fitting + blend weight + top-k threshold. The conceptual unit is "per-type sub-model architecture" -- a single structural idea but mechanically multi-knob. Ablation required before promotion: must measure one-sub-only baseline, k=5, k=10 variants to attribute lift to the right axis. Promotion blocked until ablation complete. Verified.
- next_hypothesis: per-type architecture gave -423 (direction expected). The per-type axis has more knobs to tune: (a) blend 0.3 -> 0.4 (v12 found blend=0.4 was local optimum for XGB per-type top-2; same mechanism may apply to HGB); (b) k=15 -> k=20 or k=10 (test sub-model count); (c) per-type heterogeneity (top-2 types use leaves=255 or lr=0.02 individually). Iter5 = (a) BLEND 0.3 -> 0.4 as single-knob extension of iter4. Smallest tweak, biggest historical lift across families.

## 20260519-005314-deepen-iter4_anchor_blend_04

- stage: deepen
- feature_lane: iter4_anchor_blend_04
- change_kind: hyperparameter
- hypothesis_unit: per_type_submodel_architecture
- feature_group: architecture
- anchor_run_id: 20260519-004305-deepen-iter3_anchor_plus_per_type_submodels
- status: keep
- cv_mae: 49124.757541393694
- cv_mae_std: 4966.9372918737035
- runtime_seconds: 435.84827810002025
- change_from_previous: deepen_iter5_blend_04
- hypothesis: hgb_v1 deepen iter5: single knob vs iter4 family best = SUB_MODEL_BLEND 0.3 -> 0.4. v12 family found BLEND=0.4 was the local optimum for per-type sub-models in XGB (vs 0.3 default). Apply same finding to HGB. Other settings unchanged: per-type top-15 architecture, max_iter=833, lr=0.03, leaves=127, mls=20, l2=0.1. Hypothesis: more weight on the specialized sub-model extracts more type-specific signal; if HGB benefits like XGB, iter5 lifts -5 to -50 vs iter4. Compare to iter4 (49157.82 +/- 4978.62). Expected runtime ~8 min.
- observation: cv_mae 49124.76 +/- 4966.94 at 435.9s (similar to iter4's 484.8s; blend weight changes don't change compute). cv_mae_std (4967) similar to iter4 (4979). Family best by absolute MAE; cumulative deepen lift now -828 vs lane C.
- comparison: vs iter4 (prior family best, 49157.82 +/- 4978.62), delta_mae = -33.06 (improvement direction, tiny). vs lane C anchor (49952.59), delta = -827.83. vs HGB iter22 (~50907), delta = -1782. vs v7 anchor (46308.02), delta = +2816.74. vs blend_v1 lane C (49123.80), delta = +0.96 (essentially identical -- HGB-solo with per-type now matches the v7-XGB-light + HGB equal-weight blend).
- significance: pooled_std (vs iter4) = sqrt((4966.94^2 + 4978.62^2)/2) = 4972.79; noise_band = 0.25 * 4972.79 = 1243.20. |delta_mae| = 33.06 << band -> tie_within_noise. The blend axis is flat: 0.3 -> 0.4 had essentially no effect. Per-type architecture is saturated at the iter4 blend weight.
- attribution: one-knob work item (SUB_MODEL_BLEND 0.3 -> 0.4). Verified.
- next_hypothesis: per-type architecture knobs are saturating (blend axis flat). Iter6 pivots to RICHER FEATURES -- the largest unexplored axis. Most impactful candidates: (a) fold-safe commune target encoding (rf_v2 used this with positive signal -- numeric proxy of mean conditional on commune, smoothed against global mean); (b) commune frequency (count of records per commune, proxy for urbanness); (c) interaction features (property_type x num_rooms count). Recommend iter6 = (a) commune_target_enc as a single numeric column. HGB has native cats but learns mean target gradient internally per node, NOT a smoothed mean over all rows in train. Pre-computed smoothed target encoding gives HGB a stable numeric signal it cannot derive itself. Single knob: adds one numeric column (commune_target_enc with smoothing=10). If iter6 lifts >= band, target encoding is a viable lever and iter7 adds cadastral_target_enc.

## 20260519-010320-deepen-iter5_anchor_plus_commune_target_enc

- stage: deepen
- feature_lane: iter5_anchor_plus_commune_target_enc
- change_kind: feature
- hypothesis_unit: commune_target_encoding
- feature_group: geography
- anchor_run_id: 20260519-005314-deepen-iter4_anchor_blend_04
- status: keep
- cv_mae: 49104.2484039114
- cv_mae_std: 4910.829222802105
- runtime_seconds: 462.1429705999326
- change_from_previous: deepen_iter6_commune_target_enc
- hypothesis: hgb_v1 deepen iter6: single knob vs iter5 family best = ADD commune_target_enc as a numeric feature. Smoothed target encoding of commune_first against log1p target with smooth=10 (rf_v2 anchor recipe; mean of fitted commune means blended toward global mean by smooth=10 records). Fold-safe: encoding map fit on train_records only. HGB has native categoricals for commune_first but its internal mean-target gradient is computed per-node, NOT a smoothed global mean over all train rows. Pre-computed target encoding gives HGB a stable numeric signal it cannot derive itself, enabling more aggressive splits in early trees on the target-correlated commune mean. Per-type architecture unchanged (k=15, blend=0.4). Hyperparameters unchanged. Hypothesis: target encoding adds explicit signal of commune average price, distinct from cat index. If iter6 lifts >= band (~1240), iter7 adds cadastral_target_enc; if it ties, HGB internal handling is sufficient. Compare to iter5 (49124.76 +/- 4966.94). Expected runtime ~8 min.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260519-011322-deepen-iter6_anchor_plus_transfer4

- stage: deepen
- feature_lane: iter6_anchor_plus_transfer4
- change_kind: feature
- hypothesis_unit: parcel_transfer_features
- feature_group: structural_id
- anchor_run_id: 20260519-010320-deepen-iter5_anchor_plus_commune_target_enc
- status: keep
- cv_mae: 49035.15084847083
- cv_mae_std: 4879.41823919404
- runtime_seconds: 481.3902944000438
- change_from_previous: deepen_iter7_plus_transfer_features
- hypothesis: hgb_v1 deepen iter7: single knob vs iter6 family best = ADD 4 transfer-mode features (n_transferred, n_parcels_kept, transfer_overlap_ratio, is_no_transfer) derived from parcel_ids vs transferred_parcel_ids set arithmetic. These were the v10 family signal (xgboost_v10 smoke +transfer lifted -183 vs no-transfer at v6 anchor). HGB may extract similar or larger lift since it relies more heavily on numeric features (no per-type sub-models in the global head). All other settings unchanged: per-type top-15, blend=0.4, commune_target_enc, leaves=127, lr=0.03, max_iter=833. Hypothesis: transfer features capture whether a sale included full parcel vs partial transfer -- a structural axis with no proxy in raw counts. If iter7 lifts >= band (~1240), the structural ID axis is alive and iter8 explores id token counts (parcel_id_count, transferred_parcel_id_count). Compare to iter6 (49104.25 +/- 4910.83). Expected runtime ~8-9 min.
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.

## 20260519-012337-deepen-iter7_anchor_per_type_leaves255_top2

- stage: deepen
- feature_lane: iter7_anchor_per_type_leaves255_top2
- change_kind: hyperparameter
- hypothesis_unit: per_type_hyperparam_heterogeneity
- feature_group: architecture
- anchor_run_id: 20260519-011322-deepen-iter6_anchor_plus_transfer4
- status: keep
- cv_mae: 49035.714037793085
- cv_mae_std: 4882.501876492297
- runtime_seconds: 566.0095317000523
- change_from_previous: deepen_iter8_per_type_leaves255_top2
- hypothesis: hgb_v1 deepen iter8 (per-type heterogeneity, v12 finding applied to HGB): single knob vs iter7 family best = top-2 sub-models (UNE MAISON, UN APPARTEMENT) use max_leaf_nodes=255 (vs 127 globally and for the other 13 sub-models). The two highest-volume property types have ~37%+24% of train rows and can absorb deeper trees without overfitting; the long-tail 13 sub-models keep 127 to avoid overfitting on small slices. Mirrors v12 lane A (depth=7 for top-2 vs depth=6 globally in XGB), which lifted ~-6 vs anchor in v12 -- this knob alone is small but combines with the BLEND axis already at 0.4. Anchor: iter7 (49035.15 +/- 4879.42). Expected runtime ~9 min (top-2 sub-models 2x leaves but only 2 of 15 sub-models scale).
- observation: pending: interpret fold/runtime signal before next action.
- comparison: pending: compare against previous, family best, and global best.
- significance: pending: apply pooled-std noise rule.
- attribution: one-knob work item; verify no bundled changes before promotion.
- next_hypothesis: pending: one-knob next action or gate decision.
