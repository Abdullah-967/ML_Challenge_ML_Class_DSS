"""xgboost_v14 robust-submodels deepen iter7.

Anchor: deepen iter5 (`v12_top4_mcw16_blend045`), the current family best
(46201.34 MAE). This iteration changes exactly one regularization knob:
top-4 property-type submodel blend weight 0.45 -> 0.475.

Rationale: v12's seed=2026 confirm was much noisier than seed=42. Shrinking
leaf eligibility in the specialized submodels may reduce fold-seed variance
and overfit while preserving the property-type heterogeneity signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

TARGET_KEY = "property_value"
MODEL_FAMILY = "xgboost_v14_robust_submodels"
FEATURE_LANE = "v12_top4_mcw16_blend0475"
RECIPE_VARIANT = "deepen_iter7_mcw16_blend0475"
PARAMS_SUMMARY = (
    "XGBRegressor(reg:absoluteerror,n_est=8000,lr=0.05,max_depth=6,"
    "mcw=5,subsample=0.8,colsample=0.6,reg_lambda=1.0,hist,enable_categorical=True),"
    "single_knob=top4_submodel_blend_0.45_to_0.475_on_mcw16,"
    "0.525*global+0.475*submodel(top4,depth7+mcw16+lr0.04+subs0.9+col0.7+gamma0.5)"
)
DEEP_SUBMODEL_TYPES = ("UNE MAISON", "UN APPARTEMENT", "TERRAIN DE TYPE TERRE ET PRE", "TERRAIN DE TYPE TAB")
DEEP_SUBMODEL_DEPTH = 7
HIGH_BLEND_TYPES = DEEP_SUBMODEL_TYPES
HIGH_BLEND_WEIGHT = 0.475
DEFAULT_BLEND_WEIGHT = 0.3
LOW_LR_TYPES = DEEP_SUBMODEL_TYPES
LOW_LR_VALUE = 0.04
DEFAULT_LR_VALUE = 0.05
HIGH_NEST_TYPES = ()
HIGH_NEST_VALUE = 8000
DEFAULT_NEST_VALUE = 8000
LOW_MCW_TYPES = DEEP_SUBMODEL_TYPES
LOW_MCW_VALUE = 16
DEFAULT_MCW_VALUE = 5
HIGH_SUBS_TYPES = DEEP_SUBMODEL_TYPES
HIGH_SUBS_VALUE = 0.9
DEFAULT_SUBS_VALUE = 0.8
HIGH_COL_TYPES = DEEP_SUBMODEL_TYPES
HIGH_COL_VALUE = 0.7
DEFAULT_COL_VALUE = 0.6
LOW_RLAM_TYPES = ()
LOW_RLAM_VALUE = 1.0
DEFAULT_RLAM_VALUE = 1.0
HIGH_GAMMA_TYPES = DEEP_SUBMODEL_TYPES
HIGH_GAMMA_VALUE = 0.5
DEFAULT_GAMMA_VALUE = 0.0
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


def fit_category_levels(records):
    frame = add_geo_first_tokens(pd.DataFrame(records))
    levels = {}
    for column in CATEGORICAL_COLUMNS:
        if column in frame.columns:
            levels[column] = list(pd.Series(frame[column].astype(str)).dropna().unique())
        else:
            levels[column] = []
    return levels


def make_target_array(records):
    return np.array([record[TARGET_KEY] for record in records], dtype=np.float64)


def build_model(max_depth: int = 6, learning_rate: float = 0.05, n_estimators: int = 8000, min_child_weight: int = 5, subsample: float = 0.8, colsample_bytree: float = 0.6, reg_lambda: float = 1.0, gamma: float = 0.0):
    return XGBRegressor(
        objective="reg:absoluteerror",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        gamma=gamma,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
        enable_categorical=True,
    )


def top_k_types(records, k=15, min_count=200):
    series = pd.DataFrame(records).get("property_type", pd.Series([], dtype=object)).astype(str)
    counts = series[series != "nan"].value_counts()
    counts = counts[counts >= min_count]
    return list(counts.head(k).index)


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
    y_train_log = np.log1p(y_train)

    global_model = build_model()
    global_model.fit(train_frame, y_train_log)
    pred_global = np.expm1(global_model.predict(val_frame))

    train_types = pd.DataFrame(train_records).get("property_type", pd.Series([""] * len(train_records))).astype(str).values
    val_types = pd.DataFrame(validation_records).get("property_type", pd.Series([""] * len(validation_records))).astype(str).values

    final_pred = pred_global.copy()
    sub_types = top_k_types(train_records, k=15, min_count=200)
    for sub_type in sub_types:
        train_mask = train_types == sub_type
        val_mask = val_types == sub_type
        if train_mask.sum() < 100 or val_mask.sum() == 0:
            continue
        sub_train_frame = train_frame[train_mask]
        sub_y = y_train_log[train_mask]
        sub_depth = DEEP_SUBMODEL_DEPTH if sub_type in DEEP_SUBMODEL_TYPES else 6
        sub_lr = LOW_LR_VALUE if sub_type in LOW_LR_TYPES else DEFAULT_LR_VALUE
        sub_nest = HIGH_NEST_VALUE if sub_type in HIGH_NEST_TYPES else DEFAULT_NEST_VALUE
        sub_mcw = LOW_MCW_VALUE if sub_type in LOW_MCW_TYPES else DEFAULT_MCW_VALUE
        sub_subs = HIGH_SUBS_VALUE if sub_type in HIGH_SUBS_TYPES else DEFAULT_SUBS_VALUE
        sub_col = HIGH_COL_VALUE if sub_type in HIGH_COL_TYPES else DEFAULT_COL_VALUE
        sub_rlam = LOW_RLAM_VALUE if sub_type in LOW_RLAM_TYPES else DEFAULT_RLAM_VALUE
        sub_gamma = HIGH_GAMMA_VALUE if sub_type in HIGH_GAMMA_TYPES else DEFAULT_GAMMA_VALUE
        sub_model = build_model(max_depth=sub_depth, learning_rate=sub_lr, n_estimators=sub_nest, min_child_weight=sub_mcw, subsample=sub_subs, colsample_bytree=sub_col, reg_lambda=sub_rlam, gamma=sub_gamma)
        sub_model.fit(sub_train_frame, sub_y)
        sub_pred_val = np.expm1(sub_model.predict(val_frame[val_mask]))
        blend = HIGH_BLEND_WEIGHT if sub_type in HIGH_BLEND_TYPES else DEFAULT_BLEND_WEIGHT
        final_pred[val_mask] = (1 - blend) * pred_global[val_mask] + blend * sub_pred_val
    return final_pred
