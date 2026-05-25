"""catboost_v1 smoke lane A: full global-champion-style feature backbone.

New family goal: attack the standing xgboost_v14 global winner with a genuinely
different booster rather than more XGBoost micro-tuning. This anchor keeps the
best-known numeric/date/ratio backbone and native categorical geography/property
signals, but removes all XGBoost-only specialization and blending. If CatBoost's
ordered categorical handling is materially better on commune/cadastral structure,
this is the cleanest first shot.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

TARGET_KEY = "property_value"
MODEL_FAMILY = "catboost_v1"
FEATURE_LANE = "v14_anchor_native_cats"
RECIPE_VARIANT = "smoke_lane_a_full_features"
PARAMS_SUMMARY = (
    "CatBoostRegressor(iter=1200,lr=0.05,depth=8,l2=8.0,subsample=0.8,"
    "min_data_in_leaf=20,loss=MAE,log1p),v14_anchor_native_cats,"
    "date_ordinal+ratios+built_rel_type,native_cat_geo_property"
)

DATE_EPOCH = pd.Timestamp("2014-01-01")
NUMERIC_COLUMNS = (
    "built_area",
    "house_area",
    "area_house_5plus_rooms",
    "land_area",
    "num_lots",
    "num_premises",
    "num_houses",
    "num_apartments",
    "num_commercial",
    "apartment_area",
    "num_house_5plus_rooms",
    "area_house_4_rooms",
    "num_house_4_rooms",
    "area_house_3_rooms",
    "num_house_3_rooms",
    "area_house_2_rooms",
    "num_house_2_rooms",
    "area_house_1_room",
    "num_house_1_room",
    "area_apt_5plus_rooms",
    "num_apt_5plus_rooms",
    "area_apt_4_rooms",
    "num_apt_4_rooms",
    "area_apt_3_rooms",
    "num_apt_3_rooms",
    "area_apt_2_rooms",
    "num_apt_2_rooms",
    "area_apt_1_room",
    "num_apt_1_room",
    "date_ordinal",
    "built_per_premise",
    "land_per_lot",
    "commercial_share",
    "apt_share",
    "houses_per_premise",
    "built_per_land",
    "built_rel_type",
)
CATEGORICAL_COLUMNS = (
    "property_type",
    "transaction_type",
    "commune_first",
    "cadastral_first",
)


def first_token(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (list, tuple, set)):
        for item in value:
            token = first_token(item)
            if pd.notna(token):
                return token
        return np.nan
    text = str(value).strip()
    if not text:
        return np.nan
    return text.split(",")[0].strip()


def add_geo_first_tokens(frame):
    frame = frame.copy()
    frame["commune_first"] = frame.get("commune_codes", pd.Series(np.nan, index=frame.index)).map(first_token)
    frame["cadastral_first"] = frame.get("cadastral_sections", pd.Series(np.nan, index=frame.index)).map(first_token)
    return frame


def add_date_ordinal(frame):
    frame = frame.copy()
    raw = frame.get("transaction_date", pd.Series(np.nan, index=frame.index)).map(first_token)
    parsed = pd.to_datetime(raw, errors="coerce")
    frame["date_ordinal"] = (parsed - DATE_EPOCH).dt.days.astype("Float64")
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
    type_series = train_frame.get("property_type", pd.Series(np.nan, index=train_frame.index))
    df = pd.DataFrame(
        {
            "property_type": type_series.fillna("__MISSING__").astype(str),
            "built_area": pd.to_numeric(train_frame.get("built_area"), errors="coerce"),
        }
    )
    df = df[df["built_area"].notna() & (df["built_area"] > 0)]
    if df.empty:
        return {}, 1.0
    means = df.groupby("property_type")["built_area"].mean()
    global_mean = float(df["built_area"].mean())
    if not np.isfinite(global_mean) or global_mean <= 0:
        global_mean = 1.0
    return means.to_dict(), global_mean


def add_built_rel_type(frame, type_means, global_mean):
    frame = frame.copy()
    type_series = frame.get("property_type", pd.Series(np.nan, index=frame.index)).fillna("__MISSING__").astype(str)
    type_mean = type_series.map(type_means).fillna(global_mean).astype(float)
    built = pd.to_numeric(frame.get("built_area"), errors="coerce")
    frame["built_rel_type"] = built / type_mean.replace(0, np.nan)
    return frame


def make_base_frame(records):
    frame = pd.DataFrame(records)
    frame = add_geo_first_tokens(frame)
    frame = add_date_ordinal(frame)
    frame = add_derived_ratios(frame)
    return frame


def materialize_features(frame):
    numeric = (
        frame.reindex(columns=list(NUMERIC_COLUMNS))
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    categorical = pd.DataFrame(index=frame.index)
    for column in CATEGORICAL_COLUMNS:
        values = frame.get(column, pd.Series(np.nan, index=frame.index))
        categorical[column] = values.astype("string").fillna("__MISSING__")
    return pd.concat([numeric, categorical], axis=1)


def make_target_array(records):
    return np.array([record[TARGET_KEY] for record in records], dtype=np.float64)


def build_model():
    return CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=1200,
        learning_rate=0.05,
        depth=8,
        l2_leaf_reg=8.0,
        min_data_in_leaf=20,
        bootstrap_type="Bernoulli",
        subsample=0.8,
        random_strength=1.0,
        random_seed=42,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )


def fit_predict(train_records, validation_records):
    train_frame = make_base_frame(train_records)
    type_means, global_mean = compute_built_rel_type_map(train_frame)
    train_frame = add_built_rel_type(train_frame, type_means, global_mean)

    validation_frame = make_base_frame(validation_records)
    validation_frame = add_built_rel_type(validation_frame, type_means, global_mean)

    train_features = materialize_features(train_frame)
    validation_features = materialize_features(validation_frame)
    cat_feature_indices = [train_features.columns.get_loc(column) for column in CATEGORICAL_COLUMNS]

    y_train = np.log1p(make_target_array(train_records))
    model = build_model()
    model.fit(Pool(train_features, y_train, cat_features=cat_feature_indices))
    predictions = np.expm1(model.predict(Pool(validation_features, cat_features=cat_feature_indices)))
    return np.maximum(predictions, 0.0)
