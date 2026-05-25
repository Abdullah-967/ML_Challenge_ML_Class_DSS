"""blend_v1 smoke lane B -- XGB + HGB + RF, weights = inverse OOF MAE.

Single knob vs lane A (equal weights). Same three bases, same preprocessing,
same log1p target. Only the WEIGHTING MECHANISM changes:

  Inside each outer fold:
    1. Split outer-train 80/20 -> (inner_train, inner_holdout) (random_state=42).
    2. Fit each base on inner_train, predict inner_holdout.
    3. Compute holdout MAE per base in original scale (expm1).
    4. weights_i = (1/mae_i) / sum_j(1/mae_j).
    5. Refit each base on FULL outer-train.
    6. Predict outer-val with refit bases, blend with the inner-derived weights.

Fold-safe: the inner split lives entirely inside outer-train; outer-val never
informs the weights.

Anchor for comparison: lane A 20260518-230942 (50481.36 +/- 4938.62, equal
weights). Hypothesis: XGB (~46k solo) gets ~60-70% weight, HGB and RF (~50-55k
solo) get ~15-20% each. Blend should land between XGB-solo (46.3k) and lane A
(50.5k); if it beats v7 anchor 46308, diversity axis is alive.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

TARGET_KEY = "property_value"
MODEL_FAMILY = "blend_v1"
FEATURE_LANE = "xgb2k_hgb_rf_invmae"
RECIPE_VARIANT = "smoke_lane_b_inverse_oof_mae_weights"
PARAMS_SUMMARY = (
    "blend(invmae_oof_80_20=[xgb_n2k,hgb_iter300,rf_n200]),log1p_target,"
    "shared_features=v7_numeric+native_cats_for_xgb_hgb,rf_numeric_imputed"
)
INNER_HOLDOUT_FRACTION = 0.2
INNER_SPLIT_RANDOM_STATE = 42

XGB_N_ESTIMATORS = 2000
XGB_LEARNING_RATE = 0.05
XGB_MAX_DEPTH = 6
XGB_MCW = 5
XGB_SUBSAMPLE = 0.8
XGB_COLSAMPLE = 0.6

HGB_MAX_ITER = 300
HGB_LEARNING_RATE = 0.05
HGB_MAX_LEAF = 31
HGB_MIN_SAMPLES_LEAF = 20
HGB_L2 = 0.1

RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 18
RF_MIN_SAMPLES_LEAF = 2
RF_MAX_FEATURES = 0.4

DATE_EPOCH = pd.Timestamp("2014-01-01")
USE_LOG_TARGET = True
RANDOM_STATE = 42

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


def safe_div(numerator, denominator):
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce")
    den = den.where(den > 0, np.nan)
    return num / den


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
    global_mean = df["built"].mean()
    return means.to_dict(), global_mean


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


def materialize_features_native(frame, category_levels):
    """For XGB: numeric block + pd.Categorical cats with shared codebook."""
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


def materialize_features_numeric(frame):
    """For RF: numeric-only (cats dropped to keep RF lean and consistent with rf_v2 anchor)."""
    return (
        frame.reindex(columns=list(NUMERIC_COLUMNS))
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )


def make_target_array(records):
    return np.array([record[TARGET_KEY] for record in records], dtype=np.float64)


def build_xgb():
    return XGBRegressor(
        objective="reg:absoluteerror",
        n_estimators=XGB_N_ESTIMATORS,
        learning_rate=XGB_LEARNING_RATE,
        max_depth=XGB_MAX_DEPTH,
        min_child_weight=XGB_MCW,
        subsample=XGB_SUBSAMPLE,
        colsample_bytree=XGB_COLSAMPLE,
        reg_lambda=1.0,
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        enable_categorical=True,
    )


def build_hgb(n_features, cat_indices):
    cat_mask = np.zeros(n_features, dtype=bool)
    cat_mask[cat_indices] = True
    return HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=HGB_MAX_ITER,
        learning_rate=HGB_LEARNING_RATE,
        max_leaf_nodes=HGB_MAX_LEAF,
        min_samples_leaf=HGB_MIN_SAMPLES_LEAF,
        l2_regularization=HGB_L2,
        categorical_features=cat_mask,
        random_state=RANDOM_STATE,
        early_stopping=False,
    )


def build_rf():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            min_samples_leaf=RF_MIN_SAMPLES_LEAF,
            max_features=RF_MAX_FEATURES,
            criterion="absolute_error",
            bootstrap=False,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )),
    ])


def _to_hgb_codes(frame_native):
    """Convert the pd.Categorical columns of a native frame to int codes (-1 for missing)."""
    frame_hgb = frame_native.copy()
    for column in CATEGORICAL_COLUMNS:
        codes = frame_native[column].cat.codes.astype(np.int32)
        frame_hgb[column] = codes.where(codes >= 0, -1)
    return frame_hgb


def _fit_three_bases(train_native, train_numeric, y_train_log, cat_indices):
    xgb_model = build_xgb()
    xgb_model.fit(train_native, y_train_log)

    train_hgb = _to_hgb_codes(train_native)
    hgb_model = build_hgb(train_hgb.shape[1], cat_indices)
    hgb_model.fit(train_hgb.values, y_train_log)

    rf_model = build_rf()
    rf_model.fit(train_numeric, y_train_log)

    return xgb_model, hgb_model, rf_model


def _predict_three_bases(xgb_model, hgb_model, rf_model, val_native, val_numeric):
    pred_xgb = np.expm1(xgb_model.predict(val_native))
    val_hgb = _to_hgb_codes(val_native)
    pred_hgb = np.expm1(hgb_model.predict(val_hgb.values))
    pred_rf = np.expm1(rf_model.predict(val_numeric))
    return pred_xgb, pred_hgb, pred_rf


def _inverse_mae_weights(holdout_y, pred_xgb, pred_hgb, pred_rf):
    mae_xgb = float(np.mean(np.abs(holdout_y - pred_xgb)))
    mae_hgb = float(np.mean(np.abs(holdout_y - pred_hgb)))
    mae_rf = float(np.mean(np.abs(holdout_y - pred_rf)))
    inv = np.array([1.0 / max(mae_xgb, 1e-9),
                    1.0 / max(mae_hgb, 1e-9),
                    1.0 / max(mae_rf, 1e-9)])
    weights = inv / inv.sum()
    return weights, (mae_xgb, mae_hgb, mae_rf)


def fit_predict(train_records, validation_records):
    category_levels = fit_category_levels(train_records)

    val_pre = make_feature_frame_pre(validation_records)
    train_pre_full = make_feature_frame_pre(train_records)
    type_means, global_mean = compute_built_rel_type_map(train_pre_full)
    val_pre = add_built_rel_type(val_pre, type_means, global_mean)
    train_pre_full = add_built_rel_type(train_pre_full, type_means, global_mean)

    val_native = materialize_features_native(val_pre, category_levels)
    val_numeric = materialize_features_numeric(val_pre)

    y_train_full = make_target_array(train_records)
    y_train_full_log = np.log1p(y_train_full)
    cat_indices = [val_native.columns.get_loc(c) for c in CATEGORICAL_COLUMNS]

    inner_train_idx, inner_holdout_idx = train_test_split(
        np.arange(len(train_records)),
        test_size=INNER_HOLDOUT_FRACTION,
        random_state=INNER_SPLIT_RANDOM_STATE,
        shuffle=True,
    )
    inner_train_pre = train_pre_full.iloc[inner_train_idx].reset_index(drop=True)
    inner_holdout_pre = train_pre_full.iloc[inner_holdout_idx].reset_index(drop=True)
    inner_train_native = materialize_features_native(inner_train_pre, category_levels)
    inner_train_numeric = materialize_features_numeric(inner_train_pre)
    inner_holdout_native = materialize_features_native(inner_holdout_pre, category_levels)
    inner_holdout_numeric = materialize_features_numeric(inner_holdout_pre)
    y_inner_train_log = y_train_full_log[inner_train_idx]
    y_inner_holdout = y_train_full[inner_holdout_idx]

    xgb_inner, hgb_inner, rf_inner = _fit_three_bases(
        inner_train_native, inner_train_numeric, y_inner_train_log, cat_indices
    )
    holdout_xgb, holdout_hgb, holdout_rf = _predict_three_bases(
        xgb_inner, hgb_inner, rf_inner, inner_holdout_native, inner_holdout_numeric
    )
    weights, _ = _inverse_mae_weights(y_inner_holdout, holdout_xgb, holdout_hgb, holdout_rf)
    w_xgb, w_hgb, w_rf = float(weights[0]), float(weights[1]), float(weights[2])

    train_native_full = materialize_features_native(train_pre_full, category_levels)
    train_numeric_full = materialize_features_numeric(train_pre_full)
    xgb_full, hgb_full, rf_full = _fit_three_bases(
        train_native_full, train_numeric_full, y_train_full_log, cat_indices
    )
    pred_xgb, pred_hgb, pred_rf = _predict_three_bases(
        xgb_full, hgb_full, rf_full, val_native, val_numeric
    )

    return w_xgb * pred_xgb + w_hgb * pred_hgb + w_rf * pred_rf
