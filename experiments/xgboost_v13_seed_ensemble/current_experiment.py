"""xgboost_v13_seed_ensemble smoke -- v7 bagged across 3 random seeds.

Brand-new family. Premise: every other approach in this session (HGB-only,
multi-family blend, residual stacking) has either tied v7 or regressed.
v7 is a strong single base; the cheapest path to a noise-aware improvement
is variance reduction via SEED BAGGING -- train the v7 recipe at multiple
random_state values and average the expm1 predictions.

Mechanism: pure variance reduction. Each v7 fit at a different seed explores
different random subsamples (subsample=0.8, colsample_bytree=0.6) AND
different feature/row partitions for sub-model training. The bias remains
identical (same recipe); variance falls roughly as 1/sqrt(n_seeds) if errors
are independent.

For v7 solo (cv_mae 46308 +/- 5754 seed=42), a 3-seed average should land:
  best case (independent errors): ~46308 - 0.42*5754 = ~43900 (-2400, real winner)
  typical (partial correlation):  ~46308 - 200..-400 (winner by noise band)
  worst case (perfectly correlated errors): unchanged

Seeds: 42 (v7 promoted), 2026 (v7 confirm), 1234 (new).

Expected runtime: ~3x v7 5-fold CV = ~51 min (each v7 fit per fold takes
~3.4 min on outer-train; 3 fits per outer-fold * 5 outer folds = 15 v7 fits).

Anchor for comparison: v7 promoted seed=42 46308.02 +/- 5754.24. v7 2-seed
mean (42, 2026) 46770.55. The 3-seed mean target is to lift BELOW these by
a noise-aware margin (~500+ MAE).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

TARGET_KEY = "property_value"
MODEL_FAMILY = "xgboost_v13_seed_ensemble"
FEATURE_LANE = "v7_full_seed_bag_3_logspace"
RECIPE_VARIANT = "smoke_lane_b_seed_bag_3_logspace"
PARAMS_SUMMARY = (
    "v7_full[xgb_n8k_top15_subs,blend=0.3,log1p] bagged across seeds {42,2026,1234}, "
    "log_space_avg_then_expm1 (fixes Jensen-bias of lane_a expm1_avg)"
)

SEEDS = (42, 2026, 1234)
DATE_EPOCH = pd.Timestamp("2014-01-01")
USE_LOG_TARGET = True

NUMERIC_COLUMNS = (
    "built_area", "house_area", "area_house_5plus_rooms", "land_area",
    "num_lots", "num_premises", "num_houses", "num_apartments", "num_commercial",
    "apartment_area", "num_house_5plus_rooms",
    "area_house_4_rooms", "num_house_4_rooms",
    "area_house_3_rooms", "num_house_3_rooms",
    "area_house_2_rooms", "num_house_2_rooms",
    "area_house_1_room", "num_house_1_room",
    "area_apt_5plus_rooms", "num_apt_5plus_rooms",
    "area_apt_4_rooms", "num_apt_4_rooms",
    "area_apt_3_rooms", "num_apt_3_rooms",
    "area_apt_2_rooms", "num_apt_2_rooms",
    "area_apt_1_room", "num_apt_1_room",
    "date_ordinal",
    "built_per_premise", "land_per_lot", "commercial_share", "apt_share", "houses_per_premise",
    "built_per_land",
    "built_rel_type",
)
CATEGORICAL_COLUMNS = (
    "property_type", "commune_first", "cadastral_first", "transaction_type",
    "dept_code", "region_code",
)

V7_TOP_K = 15
V7_MIN_COUNT = 200
V7_BLEND = 0.3


def first_token(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip()
    if not text:
        return np.nan
    return text.split(",")[0].strip()


def add_geo_first_tokens(frame):
    frame = frame.copy()
    if "commune_codes" in frame.columns:
        frame["commune_first"] = frame["commune_codes"].map(first_token)
    if "cadastral_sections" in frame.columns:
        frame["cadastral_first"] = frame["cadastral_sections"].map(first_token)
    return frame


def add_date_ordinal(frame):
    frame = frame.copy()
    if "transaction_date" in frame.columns:
        first_date = frame["transaction_date"].astype(str).str.split(",").str[0].str.strip()
        parsed = pd.to_datetime(first_date, errors="coerce")
        frame["date_ordinal"] = (parsed - DATE_EPOCH).dt.days.astype("Float64")
    else:
        frame["date_ordinal"] = np.nan
    return frame


def safe_div(a, b):
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    b = b.where(b > 0, np.nan)
    return a / b


def add_derived_ratios(frame):
    frame = frame.copy()
    frame["built_per_premise"] = safe_div(frame.get("built_area"), frame.get("num_premises"))
    frame["land_per_lot"] = safe_div(frame.get("land_area"), frame.get("num_lots"))
    frame["commercial_share"] = safe_div(frame.get("num_commercial"), frame.get("num_premises"))
    frame["apt_share"] = safe_div(frame.get("num_apartments"), frame.get("num_premises"))
    frame["houses_per_premise"] = safe_div(frame.get("num_houses"), frame.get("num_premises"))
    frame["built_per_land"] = safe_div(frame.get("built_area"), frame.get("land_area"))
    return frame


def compute_built_rel_type_map(train_frame):
    df = pd.DataFrame({
        "type": train_frame["property_type"].astype(str),
        "built": pd.to_numeric(train_frame.get("built_area"), errors="coerce"),
    })
    df = df[(df["type"] != "nan") & df["built"].notna() & (df["built"] > 0)]
    means = df.groupby("type")["built"].mean()
    return means.to_dict(), float(df["built"].mean())


def add_built_rel_type(frame, type_means, global_mean):
    frame = frame.copy()
    type_str = frame["property_type"].astype(str)
    type_mean_per_row = type_str.map(type_means).fillna(global_mean).astype(float)
    built = pd.to_numeric(frame.get("built_area"), errors="coerce")
    frame["built_rel_type"] = built / type_mean_per_row.replace(0, np.nan)
    return frame


def make_feature_frame_pre(records):
    return add_derived_ratios(add_date_ordinal(add_geo_first_tokens(pd.DataFrame(records))))


def fit_category_levels(records):
    frame = add_geo_first_tokens(pd.DataFrame(records))
    levels = {}
    for column in CATEGORICAL_COLUMNS:
        if column in frame.columns:
            levels[column] = list(pd.Series(frame[column].astype(str)).dropna().unique())
        else:
            levels[column] = []
    return levels


def materialize_features(frame, category_levels):
    numeric_part = (
        frame.reindex(columns=list(NUMERIC_COLUMNS))
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    cat_part = pd.DataFrame(index=frame.index)
    for column in CATEGORICAL_COLUMNS:
        levels = category_levels[column]
        series = frame[column].astype(str) if column in frame.columns else pd.Series([np.nan] * len(frame), index=frame.index)
        cat_part[column] = pd.Categorical(series, categories=levels)
    return pd.concat([numeric_part, cat_part], axis=1)


def make_target_array(records):
    return np.array([r[TARGET_KEY] for r in records], dtype=np.float64)


def build_xgb_v7(random_state):
    return XGBRegressor(
        objective="reg:absoluteerror", n_estimators=8000, learning_rate=0.05,
        max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.6,
        reg_lambda=1.0, tree_method="hist", n_jobs=-1, random_state=random_state,
        enable_categorical=True,
    )


def top_k_types(records, k=15, min_count=200):
    s = pd.DataFrame(records).get("property_type", pd.Series([], dtype=object)).astype(str)
    counts = s[s != "nan"].value_counts()
    counts = counts[counts >= min_count]
    return list(counts.head(k).index)


def v7_predict_one_seed_logspace(train_frame, val_frame, y_log, train_types, val_types, sub_types, random_state):
    """Return per-row predictions in LOG1P space (not expm1). Blending and averaging happen in log space to avoid Jensen-bias."""
    global_model = build_xgb_v7(random_state=random_state)
    global_model.fit(train_frame, y_log)
    pred_global_log = global_model.predict(val_frame).astype(np.float64)
    final_log = pred_global_log.copy()
    for sub_type in sub_types:
        train_mask = train_types == sub_type
        val_mask = val_types == sub_type
        if train_mask.sum() < 100 or val_mask.sum() == 0:
            continue
        sub_model = build_xgb_v7(random_state=random_state)
        sub_model.fit(train_frame[train_mask], y_log[train_mask])
        sub_pred_log = sub_model.predict(val_frame[val_mask]).astype(np.float64)
        final_log[val_mask] = (1 - V7_BLEND) * pred_global_log[val_mask] + V7_BLEND * sub_pred_log
    return final_log


def fit_predict(train_records, validation_records):
    category_levels = fit_category_levels(train_records)
    train_pre = make_feature_frame_pre(train_records)
    val_pre = make_feature_frame_pre(validation_records)
    type_means, global_mean = compute_built_rel_type_map(train_pre)
    train_pre = add_built_rel_type(train_pre, type_means, global_mean)
    val_pre = add_built_rel_type(val_pre, type_means, global_mean)
    train_frame = materialize_features(train_pre, category_levels)
    val_frame = materialize_features(val_pre, category_levels)
    y_train = make_target_array(train_records)
    y_log = np.log1p(y_train)

    train_types = pd.DataFrame(train_records).get("property_type", pd.Series([""] * len(train_records))).astype(str).values
    val_types = pd.DataFrame(validation_records).get("property_type", pd.Series([""] * len(validation_records))).astype(str).values
    sub_types = top_k_types(train_records, k=V7_TOP_K, min_count=V7_MIN_COUNT)

    log_preds = []
    for seed in SEEDS:
        pred_log = v7_predict_one_seed_logspace(
            train_frame, val_frame, y_log, train_types, val_types, sub_types, random_state=int(seed),
        )
        log_preds.append(pred_log)
    avg_log_pred = np.mean(np.stack(log_preds, axis=0), axis=0)
    return np.expm1(avg_log_pred)
