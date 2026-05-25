"""blend_v1 smoke lane C -- XGB + HGB equal-weight (drop RF).

Single knob vs lane A (3-base equal weights): DROP RF. Same XGB and HGB,
same preprocessing, same log1p target, same equal-weight mechanism but over
two bases instead of three.

Anchor: lane A 20260518-230942 (50481.36 +/- 4938.62, 3-base equal). Lane B
(inverse-OOF-MAE on 3 bases) tied with lane A (-271, within noise), proving
the weighting mechanism is not the bottleneck. Lane C tests whether removing
the weakest base (RF v2 confirmed ~50843 -- the slowest and one of the two
non-XGB bases) lifts the blend above the 50k floor.

Expected weights: 0.5 XGB + 0.5 HGB on expm1(pred). Expected runtime ~4-5 min
(no RF, no inner split: XGB n_est=2000 + HGB max_iter=300 only).

If lane C lands at or below ~48k MAE, the drop-weakest hypothesis is alive
and a 2-base deepen targets XGB + HGB further. If it still regresses vs v7
by >noise, the cross-family blend diversity axis is structurally dead.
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
FEATURE_LANE = "xgb2k_hgb_equal_drop_rf"
RECIPE_VARIANT = "smoke_lane_c_drop_rf_two_base_equal"
PARAMS_SUMMARY = (
    "blend(equal=[xgb_n2k,hgb_iter300],drop_rf),log1p_target,"
    "shared_features=v7_numeric+native_cats_for_xgb_hgb"
)
W_XGB = 0.5
W_HGB = 0.5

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


def fit_predict(train_records, validation_records):
    category_levels = fit_category_levels(train_records)

    train_pre = make_feature_frame_pre(train_records)
    val_pre = make_feature_frame_pre(validation_records)

    type_means, global_mean = compute_built_rel_type_map(train_pre)
    train_pre = add_built_rel_type(train_pre, type_means, global_mean)
    val_pre = add_built_rel_type(val_pre, type_means, global_mean)

    train_native = materialize_features_native(train_pre, category_levels)
    val_native = materialize_features_native(val_pre, category_levels)

    y_train = make_target_array(train_records)
    y_train_log = np.log1p(y_train)
    cat_indices = [train_native.columns.get_loc(c) for c in CATEGORICAL_COLUMNS]

    xgb_model = build_xgb()
    xgb_model.fit(train_native, y_train_log)
    pred_xgb = np.expm1(xgb_model.predict(val_native))

    train_hgb = train_native.copy()
    val_hgb = val_native.copy()
    for column in CATEGORICAL_COLUMNS:
        train_codes = train_native[column].cat.codes.astype(np.int32)
        val_codes = val_native[column].cat.codes.astype(np.int32)
        train_hgb[column] = train_codes.where(train_codes >= 0, -1)
        val_hgb[column] = val_codes.where(val_codes >= 0, -1)

    hgb_model = build_hgb(train_hgb.shape[1], cat_indices)
    hgb_model.fit(train_hgb.values, y_train_log)
    pred_hgb = np.expm1(hgb_model.predict(val_hgb.values))

    return W_XGB * pred_xgb + W_HGB * pred_hgb
