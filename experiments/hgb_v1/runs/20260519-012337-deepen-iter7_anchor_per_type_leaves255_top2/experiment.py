"""hgb_v1 smoke lane A -- HGB on v7 feature pipeline, full features.

Brand-new family. HistGradientBoostingRegressor has no MFM workspace despite
being the listed global champion class (HGB iter22 at 50,907 per CLAUDE.md).
The full hyperparameter axis (max_iter, learning_rate, max_leaf_nodes,
min_samples_leaf, l2_regularization, loss) is unmapped.

Smoke triad design (3 fair feature lanes, single estimator config):
  - Lane A (this file): full v7-style features = numeric + native cats +
    derived ratios + built_rel_type group statistic. Primary anchor.
  - Lane B: numeric only (drop cats and ratios). Tests cat contribution.
  - Lane C: numeric + cats only (drop derived ratios + built_rel_type).
    Tests ratio contribution.

Estimator (fixed across lanes for fair comparison):
  HistGradientBoostingRegressor(
    loss="absolute_error", max_iter=500, learning_rate=0.05,
    max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=0.1,
    categorical_features=<mask>, random_state=42, early_stopping=False,
  )
  log1p target (mirrors v7 / HGB iter22).

Anchor for comparison: v7 promoted 2-seed mean 46,770.55 (seed=42 46,308.02);
HGB iter22 listed global champion ~50,907.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

TARGET_KEY = "property_value"
MODEL_FAMILY = "hgb_v1"
FEATURE_LANE = "iter7_anchor_per_type_leaves255_top2"
RECIPE_VARIANT = "deepen_iter8_per_type_leaves255_top2"
PARAMS_SUMMARY = (
    "HGB(abs_error,max_iter=833,lr=0.03,leaves=127,mls=20,l2=0.1,native_cats),"
    "log1p_target,0.6*global+0.4*submodel(top15_types_min200),+target_enc+transfer4,"
    "top2_submodel(leaves=255)"
)
TOP_K_TYPES = 15
TOP_K_MIN_COUNT = 200
SUB_MODEL_BLEND = 0.4
INCLUDE_COMMUNE_TARGET_ENC = True
TARGET_ENC_SMOOTH = 10
INCLUDE_TRANSFER_FEATURES = True
DEEP_SUBMODEL_TYPES = ("UNE MAISON", "UN APPARTEMENT")
DEEP_SUBMODEL_LEAVES = 255

HGB_LOSS = "absolute_error"
HGB_MAX_ITER = 833
HGB_LEARNING_RATE = 0.03
HGB_MAX_LEAF = 127
HGB_MIN_SAMPLES_LEAF = 20
HGB_L2 = 0.1

DATE_EPOCH = pd.Timestamp("2014-01-01")
USE_LOG_TARGET = True
RANDOM_STATE = 42

INCLUDE_CATEGORICALS = True
INCLUDE_DERIVED_RATIOS = False
INCLUDE_BUILT_REL_TYPE = False

NUMERIC_COLUMNS_BASE = (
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
)
DERIVED_RATIO_COLUMNS = (
    "built_per_premise", "land_per_lot", "commercial_share",
    "apt_share", "houses_per_premise", "built_per_land",
)
BUILT_REL_TYPE_COLUMN = "built_rel_type"
CATEGORICAL_COLUMNS = (
    "property_type", "commune_first", "cadastral_first", "transaction_type",
    "dept_code", "region_code",
)


def _numeric_columns():
    cols = list(NUMERIC_COLUMNS_BASE)
    if INCLUDE_DERIVED_RATIOS:
        cols += list(DERIVED_RATIO_COLUMNS)
    if INCLUDE_BUILT_REL_TYPE:
        cols.append(BUILT_REL_TYPE_COLUMN)
    if INCLUDE_COMMUNE_TARGET_ENC:
        cols.append("commune_target_enc")
    if INCLUDE_TRANSFER_FEATURES:
        cols += ["n_transferred", "n_parcels_kept", "transfer_overlap_ratio", "is_no_transfer"]
    return tuple(cols)


def _to_id_set(value):
    if value is None:
        return set()
    if isinstance(value, float) and np.isnan(value):
        return set()
    if isinstance(value, list):
        return {str(x).strip() for x in value if str(x).strip() and str(x).strip() != "None"}
    text = str(value).strip()
    if not text or text == "None":
        return set()
    return {tok.strip() for tok in text.split(",") if tok.strip() and tok.strip() != "None"}


def add_transfer_features(frame):
    frame = frame.copy()
    pi_sets = frame.get("parcel_ids", pd.Series([None] * len(frame))).map(_to_id_set)
    tpi_sets = frame.get("transferred_parcel_ids", pd.Series([None] * len(frame))).map(_to_id_set)
    n_tpi = tpi_sets.map(len)
    inter = [len(p & t) for p, t in zip(pi_sets, tpi_sets)]
    union = [len(p | t) for p, t in zip(pi_sets, tpi_sets)]
    overlap_ratio = [(inter[i] / union[i]) if union[i] > 0 else np.nan for i in range(len(frame))]
    frame["n_transferred"] = n_tpi.astype(float)
    frame["n_parcels_kept"] = pd.Series(inter, index=frame.index, dtype=float)
    frame["transfer_overlap_ratio"] = pd.Series(overlap_ratio, index=frame.index, dtype=float)
    frame["is_no_transfer"] = (n_tpi == 0).astype(float)
    return frame


def fit_target_encoding(commune_series, target_array, smooth):
    df = pd.DataFrame({"c": commune_series.values, "y": target_array})
    df = df.dropna(subset=["c"])
    global_mean = float(np.mean(target_array))
    grouped = df.groupby("c")["y"]
    counts = grouped.count()
    means = grouped.mean()
    encoded = (counts * means + smooth * global_mean) / (counts + smooth)
    return encoded.to_dict(), global_mean


def apply_target_encoding(commune_series, encoding_map, fallback):
    return commune_series.astype(str).map(encoding_map).astype(float).fillna(fallback)


def _active_categoricals():
    return CATEGORICAL_COLUMNS if INCLUDE_CATEGORICALS else ()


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
    frame = add_date_ordinal(add_geo_first_tokens(pd.DataFrame(records)))
    if INCLUDE_DERIVED_RATIOS:
        frame = add_derived_ratios(frame)
    if INCLUDE_TRANSFER_FEATURES:
        frame = add_transfer_features(frame)
    return frame


def fit_category_levels(records):
    frame = add_geo_first_tokens(pd.DataFrame(records))
    levels = {}
    for column in _active_categoricals():
        if column in frame.columns:
            levels[column] = list(pd.Series(frame[column].astype(str)).dropna().unique())
        else:
            levels[column] = []
    return levels


def materialize_features(frame, category_levels):
    numeric_cols = _numeric_columns()
    cat_cols = _active_categoricals()
    numeric_part = (
        frame.reindex(columns=list(numeric_cols))
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    if not cat_cols:
        return numeric_part
    cat_part = pd.DataFrame(index=frame.index)
    for column in cat_cols:
        levels = category_levels[column]
        series = frame[column].astype(str) if column in frame.columns else pd.Series([np.nan] * len(frame), index=frame.index)
        cat_part[column] = pd.Categorical(series, categories=levels)
    return pd.concat([numeric_part, cat_part], axis=1)


def make_target_array(records):
    return np.array([record[TARGET_KEY] for record in records], dtype=np.float64)


def build_hgb(n_features, cat_indices, max_leaf=None):
    if max_leaf is None:
        max_leaf = HGB_MAX_LEAF
    cat_mask = np.zeros(n_features, dtype=bool)
    for i in cat_indices:
        cat_mask[i] = True
    return HistGradientBoostingRegressor(
        loss=HGB_LOSS,
        max_iter=HGB_MAX_ITER,
        learning_rate=HGB_LEARNING_RATE,
        max_leaf_nodes=max_leaf,
        min_samples_leaf=HGB_MIN_SAMPLES_LEAF,
        l2_regularization=HGB_L2,
        categorical_features=cat_mask if cat_indices else None,
        random_state=RANDOM_STATE,
        early_stopping=False,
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

    if INCLUDE_BUILT_REL_TYPE:
        type_means, global_mean = compute_built_rel_type_map(train_pre)
        train_pre = add_built_rel_type(train_pre, type_means, global_mean)
        val_pre = add_built_rel_type(val_pre, type_means, global_mean)

    y_train_raw = make_target_array(train_records)
    if INCLUDE_COMMUNE_TARGET_ENC:
        enc_map, te_global_mean = fit_target_encoding(train_pre["commune_first"], y_train_raw, TARGET_ENC_SMOOTH)
        train_pre["commune_target_enc"] = apply_target_encoding(train_pre["commune_first"], enc_map, te_global_mean)
        val_pre["commune_target_enc"] = apply_target_encoding(val_pre["commune_first"], enc_map, te_global_mean)

    train_frame = materialize_features(train_pre, category_levels)
    val_frame = materialize_features(val_pre, category_levels)

    cat_cols = _active_categoricals()
    cat_indices = [train_frame.columns.get_loc(c) for c in cat_cols] if cat_cols else []

    if cat_indices:
        train_arr = train_frame.copy()
        val_arr = val_frame.copy()
        for column in cat_cols:
            train_codes = train_frame[column].cat.codes.astype(np.int32)
            val_codes = val_frame[column].cat.codes.astype(np.int32)
            train_arr[column] = train_codes.where(train_codes >= 0, -1)
            val_arr[column] = val_codes.where(val_codes >= 0, -1)
        train_x = train_arr.values
        val_x = val_arr.values
    else:
        train_x = train_frame.values
        val_x = val_frame.values

    y_train = make_target_array(train_records)
    y_train_log = np.log1p(y_train)

    global_model = build_hgb(train_x.shape[1], cat_indices)
    global_model.fit(train_x, y_train_log)
    pred_global = np.expm1(global_model.predict(val_x))

    train_types = pd.DataFrame(train_records).get("property_type", pd.Series([""] * len(train_records))).astype(str).values
    val_types = pd.DataFrame(validation_records).get("property_type", pd.Series([""] * len(validation_records))).astype(str).values

    final_pred = pred_global.copy()
    sub_types = top_k_types(train_records, k=TOP_K_TYPES, min_count=TOP_K_MIN_COUNT)
    for sub_type in sub_types:
        train_mask = train_types == sub_type
        val_mask = val_types == sub_type
        if train_mask.sum() < 100 or val_mask.sum() == 0:
            continue
        sub_train_x = train_x[train_mask]
        sub_y = y_train_log[train_mask]
        sub_leaves = DEEP_SUBMODEL_LEAVES if sub_type in DEEP_SUBMODEL_TYPES else HGB_MAX_LEAF
        sub_model = build_hgb(sub_train_x.shape[1], cat_indices, max_leaf=sub_leaves)
        sub_model.fit(sub_train_x, sub_y)
        sub_pred = np.expm1(sub_model.predict(val_x[val_mask]))
        final_pred[val_mask] = (1 - SUB_MODEL_BLEND) * pred_global[val_mask] + SUB_MODEL_BLEND * sub_pred
    return final_pred
