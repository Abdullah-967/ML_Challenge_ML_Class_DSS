"""xgboost_v16 outlier-robust — anchor + single outlier-handling knob.

Anchor: xgboost_v14 deepen iter10 (`v12_top4_mcw19_blend045`), the current
family-best at 46,191.49 seed=42 CV-MAE. This family adds exactly ONE knob on
top of that frozen recipe: how extreme-target training rows are handled.

Motivation: the train target is heavy-tailed (max 76.1M EUR, p99 ~625k,
median 96k). The top 1% highest-value rows contribute ~26% of total MAE. The
leaderboard test set scores 41,401 — close to the *clean* CV folds — so it is
far less outlier-heavy than the outlier-inflated 5-fold CV mean. Reducing the
training influence of monster rows should sharpen typical-row predictions
(the leaderboard proxy) at small cost to the rare extreme rows.

`OUTLIER_MODE` selects the knob (exactly one mechanism per run, all fold-safe —
every threshold is a percentile of the *fold's own* training split):

  - "none"      : v14 anchor, unchanged. Control / trimmed-MAE baseline.
  - "weight"    : sample-weight down-weighting. Rows with y > p(OUTLIER_PCTL)
                  get weight (thr / y) ** WEIGHT_EXPONENT; others weight 1.
  - "winsorize" : cap training targets at p(WINSOR_PCTL) before log1p.
  - "trim"      : drop training rows with y > p(TRIM_PCTL) entirely.

Predictions are never altered or clipped; only the training signal changes.
Each run also appends per-fold (y_true, y_pred) to `oof_capture.jsonl` in the
run directory so `trimmed_diag.py` can compute the leaderboard-proxy
trimmed-MAE without re-fitting.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

TARGET_KEY = "property_value"
MODEL_FAMILY = "xgboost_v16_outlier_robust"
FEATURE_LANE = "v14_anchor_outlier_none"
RECIPE_VARIANT = "smoke_anchor_outlier_none"

# --- Outlier-handling knob (the single lever this family explores) ---
OUTLIER_MODE = "none"       # none | weight | winsorize | trim
OUTLIER_PCTL = 99.0         # weight: threshold percentile of fold-train target
WEIGHT_EXPONENT = 1.0       # weight: down-weight curve steepness
WINSOR_PCTL = 99.5          # winsorize: cap percentile of fold-train target
TRIM_PCTL = 99.5            # trim: drop fold-train rows above this percentile

PARAMS_SUMMARY = (
    "XGBRegressor(reg:absoluteerror,n_est=8000,lr=0.05,max_depth=6,mcw=5,"
    "subsample=0.8,colsample=0.6,reg_lambda=1.0,hist,enable_categorical=True),"
    "v14_anchor_top4_submodels(depth7+mcw19+lr0.04+subs0.9+col0.7+gamma0.5,blend0.45),"
    f"single_knob=outlier_mode_{OUTLIER_MODE}"
)

# --- v14 frozen recipe constants ---
DEEP_SUBMODEL_TYPES = ("UNE MAISON", "UN APPARTEMENT", "TERRAIN DE TYPE TERRE ET PRE", "TERRAIN DE TYPE TAB")
DEEP_SUBMODEL_DEPTH = 7
DEFAULT_SUBMODEL_DEPTH = 6
HIGH_BLEND_WEIGHT = 0.45
DEFAULT_BLEND_WEIGHT = 0.3
LOW_LR_VALUE = 0.04
DEFAULT_LR_VALUE = 0.05
SUBMODEL_NEST = 8000
LOW_MCW_VALUE = 19
DEFAULT_MCW_VALUE = 5
HIGH_SUBS_VALUE = 0.9
DEFAULT_SUBS_VALUE = 0.8
HIGH_COL_VALUE = 0.7
DEFAULT_COL_VALUE = 0.6
SUBMODEL_RLAM = 1.0
HIGH_GAMMA_VALUE = 0.5
DEFAULT_GAMMA_VALUE = 0.0
DATE_EPOCH = pd.Timestamp("2014-01-01")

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

# OOF capture: truncated once at module import, appended once per CV fold.
_CAPTURE_PATH = Path(__file__).resolve().parent / "oof_capture.jsonl"
try:
    _CAPTURE_PATH.write_text("", encoding="utf-8")
except OSError:
    pass


def _capture_fold(y_true, y_pred):
    import json
    try:
        with open(_CAPTURE_PATH, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "outlier_mode": OUTLIER_MODE,
                "y_true": [float(v) for v in y_true],
                "y_pred": [float(v) for v in y_pred],
            }) + "\n")
    except OSError:
        pass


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


def build_submodel(sub_type):
    is_deep = sub_type in DEEP_SUBMODEL_TYPES
    return build_model(
        max_depth=DEEP_SUBMODEL_DEPTH if is_deep else DEFAULT_SUBMODEL_DEPTH,
        learning_rate=LOW_LR_VALUE if is_deep else DEFAULT_LR_VALUE,
        n_estimators=SUBMODEL_NEST,
        min_child_weight=LOW_MCW_VALUE if is_deep else DEFAULT_MCW_VALUE,
        subsample=HIGH_SUBS_VALUE if is_deep else DEFAULT_SUBS_VALUE,
        colsample_bytree=HIGH_COL_VALUE if is_deep else DEFAULT_COL_VALUE,
        reg_lambda=SUBMODEL_RLAM,
        gamma=HIGH_GAMMA_VALUE if is_deep else DEFAULT_GAMMA_VALUE,
    )


def top_k_types(records, k=15, min_count=200):
    series = pd.DataFrame(records).get("property_type", pd.Series([], dtype=object)).astype(str)
    counts = series[series != "nan"].value_counts()
    counts = counts[counts >= min_count]
    return list(counts.head(k).index)


def outlier_sample_weight(y_raw):
    """Fold-safe down-weighting of extreme-target rows. Returns weights aligned to y_raw."""
    thr = float(np.percentile(y_raw, OUTLIER_PCTL))
    weights = np.ones_like(y_raw, dtype=np.float64)
    extreme = y_raw > thr
    if extreme.any() and thr > 0:
        weights[extreme] = (thr / y_raw[extreme]) ** WEIGHT_EXPONENT
    return weights


def fit_predict(train_records, validation_records):
    category_levels = fit_category_levels(train_records)

    train_pre = make_feature_frame_pre(train_records)
    val_pre = make_feature_frame_pre(validation_records)

    type_means, global_mean = compute_built_rel_type_map(train_pre)
    train_pre = add_built_rel_type(train_pre, type_means, global_mean)
    val_pre = add_built_rel_type(val_pre, type_means, global_mean)

    train_frame = materialize_features(train_pre, category_levels)
    val_frame = materialize_features(val_pre, category_levels)

    y_raw = make_target_array(train_records)
    train_types = pd.DataFrame(train_records).get("property_type", pd.Series([""] * len(train_records))).astype(str).values
    val_types = pd.DataFrame(validation_records).get("property_type", pd.Series([""] * len(validation_records))).astype(str).values

    # --- single outlier-handling knob, all thresholds from fold-train only ---
    sample_weight = None
    y_used = y_raw
    if OUTLIER_MODE == "weight":
        sample_weight = outlier_sample_weight(y_raw)
    elif OUTLIER_MODE == "winsorize":
        cap = float(np.percentile(y_raw, WINSOR_PCTL))
        y_used = np.minimum(y_raw, cap)
    elif OUTLIER_MODE == "trim":
        cap = float(np.percentile(y_raw, TRIM_PCTL))
        keep = y_raw <= cap
        train_frame = train_frame.loc[keep].reset_index(drop=True)
        y_used = y_raw[keep]
        train_types = train_types[keep]
    elif OUTLIER_MODE != "none":
        raise ValueError(f"unknown OUTLIER_MODE: {OUTLIER_MODE}")

    y_train_log = np.log1p(y_used)

    global_model = build_model()
    global_model.fit(train_frame, y_train_log, sample_weight=sample_weight)
    pred_global = np.expm1(global_model.predict(val_frame))

    final_pred = pred_global.copy()
    sub_types = top_k_types(train_records, k=15, min_count=200)
    for sub_type in sub_types:
        train_mask = train_types == sub_type
        val_mask = val_types == sub_type
        if train_mask.sum() < 100 or val_mask.sum() == 0:
            continue
        sub_train_frame = train_frame[train_mask]
        sub_y = y_train_log[train_mask]
        sub_weight = sample_weight[train_mask] if sample_weight is not None else None
        sub_model = build_submodel(sub_type)
        sub_model.fit(sub_train_frame, sub_y, sample_weight=sub_weight)
        sub_pred_val = np.expm1(sub_model.predict(val_frame[val_mask]))
        blend = HIGH_BLEND_WEIGHT if sub_type in DEEP_SUBMODEL_TYPES else DEFAULT_BLEND_WEIGHT
        final_pred[val_mask] = (1 - blend) * pred_global[val_mask] + blend * sub_pred_val

    val_targets = [record.get(TARGET_KEY) for record in validation_records]
    if all(v is not None for v in val_targets):
        _capture_fold(val_targets, final_pred)

    return final_pred
