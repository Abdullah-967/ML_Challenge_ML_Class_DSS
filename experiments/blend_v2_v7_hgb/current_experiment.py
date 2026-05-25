"""blend_v2_v7_hgb smoke lane A -- v7-full + hgb_v1 iter7 fold-safe blend, w=0.7.

Brand-new family. Premise: blend_v1 (smoke parked) used XGB-light (n_est=2000)
and HGB-default and could not lift the blend below the strongest base.
hgb_v1 (smoke + 8 deepen iters) plateaued at 49,035 -- ~2,727 above v7-promoted's
46,308 -- because every HGB-only knob ties within noise after the per-type
architectural pivot.

This family uses v7-FULL (the actual best confirmed XGB recipe) as the dominant
base and adds hgb_v1 iter7 (HGB + per-type + transfer features + target enc)
as the diversity base. Both fold-safe, both trained on outer-train, predicted
on outer-val. Blend = w_v7 * pred_v7 + (1-w_v7) * pred_hgb on expm1
predictions. Initial weight w_v7=0.7 (v7-heavy).

Expected runtime: ~17 min (v7 5-fold) + ~8 min (hgb 5-fold) = ~25 min. Over the
10-min cap with user approval.

Anchor for comparison: v7 promoted seed=42 46,308.02 +/- 5,754.24. v7
2-seed mean 46,770.55. hgb_v1 iter7 49,035.15 +/- 4,879.42 (gap 2,727 vs v7
solo). Hypothesis: blend with 0.7 v7 / 0.3 hgb lifts -0 to -400 vs v7 solo;
if it lifts >= 250 (noise-band ~1340) the family is a true winner; if it
ties or lifts marginally it documents the achievable blend ceiling.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor

TARGET_KEY = "property_value"
MODEL_FAMILY = "blend_v2_v7_hgb"
FEATURE_LANE = "v7full_plus_hgb_residual_stack"
RECIPE_VARIANT = "smoke_lane_c_residual_stacking"
PARAMS_SUMMARY = (
    "stack(v7_full + HGB_on_v7_residuals_70_30_inner_split),"
    "log1p_target_for_v7,raw_residual_target_for_HGB,fold_safe"
)

INNER_HOLDOUT_FRACTION = 0.3
INNER_SPLIT_RANDOM_STATE = 42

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
HGB_EXTRA_NUMERIC = (
    "commune_target_enc",
    "n_transferred", "n_parcels_kept", "transfer_overlap_ratio", "is_no_transfer",
)
TARGET_ENC_SMOOTH = 10

V7_TOP_K = 15
V7_MIN_COUNT = 200
V7_BLEND = 0.3

HGB_TOP_K = 15
HGB_MIN_COUNT = 200
HGB_BLEND = 0.4
HGB_MAX_ITER = 833
HGB_LR = 0.03
HGB_MAX_LEAF = 127
HGB_DEEP_TYPES = ("UNE MAISON", "UN APPARTEMENT")
HGB_DEEP_LEAVES = 255


def first_token(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip()
    if not text:
        return np.nan
    return text.split(",")[0].strip()


def _to_id_set(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    if isinstance(value, list):
        return {str(x).strip() for x in value if str(x).strip() and str(x).strip() != "None"}
    text = str(value).strip()
    if not text or text == "None":
        return set()
    return {tok.strip() for tok in text.split(",") if tok.strip() and tok.strip() != "None"}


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


def add_transfer_features(frame):
    frame = frame.copy()
    pi_sets = frame.get("parcel_ids", pd.Series([None] * len(frame))).map(_to_id_set)
    tpi_sets = frame.get("transferred_parcel_ids", pd.Series([None] * len(frame))).map(_to_id_set)
    n_tpi = tpi_sets.map(len)
    inter = [len(p & t) for p, t in zip(pi_sets, tpi_sets)]
    union = [len(p | t) for p, t in zip(pi_sets, tpi_sets)]
    overlap = [(inter[i] / union[i]) if union[i] > 0 else np.nan for i in range(len(frame))]
    frame["n_transferred"] = n_tpi.astype(float)
    frame["n_parcels_kept"] = pd.Series(inter, index=frame.index, dtype=float)
    frame["transfer_overlap_ratio"] = pd.Series(overlap, index=frame.index, dtype=float)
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


def fit_category_levels(records):
    frame = add_geo_first_tokens(pd.DataFrame(records))
    levels = {}
    for column in CATEGORICAL_COLUMNS:
        if column in frame.columns:
            levels[column] = list(pd.Series(frame[column].astype(str)).dropna().unique())
        else:
            levels[column] = []
    return levels


def materialize_v7(frame, category_levels):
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


def materialize_hgb(frame, category_levels):
    """HGB uses the v7 numerics MINUS ratios + built_rel_type, PLUS commune_target_enc and 4 transfer features. Cats kept."""
    drop = {"built_per_premise", "land_per_lot", "commercial_share",
            "apt_share", "houses_per_premise", "built_per_land", "built_rel_type"}
    hgb_numeric = [c for c in NUMERIC_COLUMNS if c not in drop] + list(HGB_EXTRA_NUMERIC)
    numeric_part = (
        frame.reindex(columns=hgb_numeric)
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


def build_xgb_v7():
    return XGBRegressor(
        objective="reg:absoluteerror", n_estimators=8000, learning_rate=0.05,
        max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.6,
        reg_lambda=1.0, tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE,
        enable_categorical=True,
    )


def build_hgb(n_features, cat_indices, max_leaf=None):
    if max_leaf is None:
        max_leaf = HGB_MAX_LEAF
    mask = np.zeros(n_features, dtype=bool)
    for i in cat_indices:
        mask[i] = True
    return HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=HGB_MAX_ITER, learning_rate=HGB_LR,
        max_leaf_nodes=max_leaf, min_samples_leaf=20, l2_regularization=0.1,
        categorical_features=mask if cat_indices else None,
        random_state=RANDOM_STATE, early_stopping=False,
    )


def top_k_types(records, k=15, min_count=200):
    s = pd.DataFrame(records).get("property_type", pd.Series([], dtype=object)).astype(str)
    counts = s[s != "nan"].value_counts()
    counts = counts[counts >= min_count]
    return list(counts.head(k).index)


def predict_v7(train_records, validation_records):
    category_levels = fit_category_levels(train_records)
    train_pre = add_derived_ratios(add_date_ordinal(add_geo_first_tokens(pd.DataFrame(train_records))))
    val_pre = add_derived_ratios(add_date_ordinal(add_geo_first_tokens(pd.DataFrame(validation_records))))
    type_means, global_mean = compute_built_rel_type_map(train_pre)
    train_pre = add_built_rel_type(train_pre, type_means, global_mean)
    val_pre = add_built_rel_type(val_pre, type_means, global_mean)
    train_frame = materialize_v7(train_pre, category_levels)
    val_frame = materialize_v7(val_pre, category_levels)
    y_train = make_target_array(train_records)
    y_log = np.log1p(y_train)

    global_model = build_xgb_v7()
    global_model.fit(train_frame, y_log)
    pred_global = np.expm1(global_model.predict(val_frame))

    train_types = pd.DataFrame(train_records).get("property_type", pd.Series([""] * len(train_records))).astype(str).values
    val_types = pd.DataFrame(validation_records).get("property_type", pd.Series([""] * len(validation_records))).astype(str).values
    final_pred = pred_global.copy()
    for sub_type in top_k_types(train_records, k=V7_TOP_K, min_count=V7_MIN_COUNT):
        train_mask = train_types == sub_type
        val_mask = val_types == sub_type
        if train_mask.sum() < 100 or val_mask.sum() == 0:
            continue
        sub_model = build_xgb_v7()
        sub_model.fit(train_frame[train_mask], y_log[train_mask])
        sub_pred = np.expm1(sub_model.predict(val_frame[val_mask]))
        final_pred[val_mask] = (1 - V7_BLEND) * pred_global[val_mask] + V7_BLEND * sub_pred
    return final_pred


def predict_hgb(train_records, validation_records):
    category_levels = fit_category_levels(train_records)
    train_pre = add_date_ordinal(add_geo_first_tokens(pd.DataFrame(train_records)))
    val_pre = add_date_ordinal(add_geo_first_tokens(pd.DataFrame(validation_records)))
    train_pre = add_transfer_features(train_pre)
    val_pre = add_transfer_features(val_pre)

    y_train = make_target_array(train_records)
    enc_map, te_mean = fit_target_encoding(train_pre["commune_first"], y_train, TARGET_ENC_SMOOTH)
    train_pre["commune_target_enc"] = apply_target_encoding(train_pre["commune_first"], enc_map, te_mean)
    val_pre["commune_target_enc"] = apply_target_encoding(val_pre["commune_first"], enc_map, te_mean)

    train_frame = materialize_hgb(train_pre, category_levels)
    val_frame = materialize_hgb(val_pre, category_levels)
    cat_indices = [train_frame.columns.get_loc(c) for c in CATEGORICAL_COLUMNS]

    train_arr = train_frame.copy()
    val_arr = val_frame.copy()
    for c in CATEGORICAL_COLUMNS:
        tc = train_frame[c].cat.codes.astype(np.int32)
        vc = val_frame[c].cat.codes.astype(np.int32)
        train_arr[c] = tc.where(tc >= 0, -1)
        val_arr[c] = vc.where(vc >= 0, -1)
    train_x = train_arr.values
    val_x = val_arr.values

    y_log = np.log1p(y_train)
    global_model = build_hgb(train_x.shape[1], cat_indices)
    global_model.fit(train_x, y_log)
    pred_global = np.expm1(global_model.predict(val_x))

    train_types = pd.DataFrame(train_records).get("property_type", pd.Series([""] * len(train_records))).astype(str).values
    val_types = pd.DataFrame(validation_records).get("property_type", pd.Series([""] * len(validation_records))).astype(str).values
    final_pred = pred_global.copy()
    for sub_type in top_k_types(train_records, k=HGB_TOP_K, min_count=HGB_MIN_COUNT):
        train_mask = train_types == sub_type
        val_mask = val_types == sub_type
        if train_mask.sum() < 100 or val_mask.sum() == 0:
            continue
        sub_leaves = HGB_DEEP_LEAVES if sub_type in HGB_DEEP_TYPES else HGB_MAX_LEAF
        sub_model = build_hgb(train_x.shape[1], cat_indices, max_leaf=sub_leaves)
        sub_model.fit(train_x[train_mask], y_log[train_mask])
        sub_pred = np.expm1(sub_model.predict(val_x[val_mask]))
        final_pred[val_mask] = (1 - HGB_BLEND) * pred_global[val_mask] + HGB_BLEND * sub_pred
    return final_pred


def predict_hgb_residuals(inner_train_records, inner_holdout_records, residuals_holdout, target_records):
    """Train HGB on (inner_holdout features, residuals_holdout) and predict target_records.

    inner_train_records: used only to fit the commune target encoding (more rows = better encoding).
    inner_holdout_records: rows where we have clean OOF v7 residuals — HGB training set.
    residuals_holdout: numpy array of residuals (price scale, can be negative) on inner_holdout.
    target_records: outer-val records to predict residuals for.
    """
    category_levels = fit_category_levels(inner_train_records + inner_holdout_records)

    inner_holdout_pre = add_transfer_features(
        add_date_ordinal(add_geo_first_tokens(pd.DataFrame(inner_holdout_records)))
    )
    target_pre = add_transfer_features(
        add_date_ordinal(add_geo_first_tokens(pd.DataFrame(target_records)))
    )

    y_inner_train_for_te = make_target_array(inner_train_records)
    inner_train_pre = add_date_ordinal(add_geo_first_tokens(pd.DataFrame(inner_train_records)))
    enc_map, te_mean = fit_target_encoding(inner_train_pre["commune_first"], y_inner_train_for_te, TARGET_ENC_SMOOTH)
    inner_holdout_pre["commune_target_enc"] = apply_target_encoding(inner_holdout_pre["commune_first"], enc_map, te_mean)
    target_pre["commune_target_enc"] = apply_target_encoding(target_pre["commune_first"], enc_map, te_mean)

    train_frame = materialize_hgb(inner_holdout_pre, category_levels)
    val_frame = materialize_hgb(target_pre, category_levels)
    cat_indices = [train_frame.columns.get_loc(c) for c in CATEGORICAL_COLUMNS]

    train_arr = train_frame.copy()
    val_arr = val_frame.copy()
    for c in CATEGORICAL_COLUMNS:
        tc = train_frame[c].cat.codes.astype(np.int32)
        vc = val_frame[c].cat.codes.astype(np.int32)
        train_arr[c] = tc.where(tc >= 0, -1)
        val_arr[c] = vc.where(vc >= 0, -1)
    train_x = train_arr.values
    val_x = val_arr.values

    model = build_hgb(train_x.shape[1], cat_indices)
    model.fit(train_x, residuals_holdout)
    return model.predict(val_x)


def fit_predict(train_records, validation_records):
    n = len(train_records)
    rng = np.random.RandomState(INNER_SPLIT_RANDOM_STATE)
    idx = rng.permutation(n)
    cut = int((1.0 - INNER_HOLDOUT_FRACTION) * n)
    inner_train_idx = idx[:cut]
    inner_holdout_idx = idx[cut:]
    inner_train = [train_records[i] for i in inner_train_idx]
    inner_holdout = [train_records[i] for i in inner_holdout_idx]

    pred_v7_inner_on_holdout = predict_v7(inner_train, inner_holdout)
    y_inner_holdout = np.array([r[TARGET_KEY] for r in inner_holdout], dtype=np.float64)
    residuals_holdout = y_inner_holdout - pred_v7_inner_on_holdout

    pred_v7_outer_val = predict_v7(train_records, validation_records)
    pred_residual_outer_val = predict_hgb_residuals(
        inner_train, inner_holdout, residuals_holdout, validation_records
    )
    return pred_v7_outer_val + pred_residual_outer_val
