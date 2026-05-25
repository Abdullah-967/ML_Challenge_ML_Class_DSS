"""blend_v3_xgb_v12_catboost smoke lane A.

New family goal: use CatBoost as a diversity source rather than a standalone
winner. Local one-fold debug showed a consistent lift when blending the
xgboost_v12 best checkpoint with a faster CatBoost anchor, with the best tested
weight at 0.25 on CatBoost.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

TARGET_KEY = "property_value"
MODEL_FAMILY = "blend_v3_xgb_v12_catboost"
FEATURE_LANE = "xgbv12_plus_catv1_fast_w025"
RECIPE_VARIANT = "smoke_lane_a_xgbv12_plus_catboost_w025"
PARAMS_SUMMARY = (
    "0.75*xgboost_v12_best_experiment+0.25*catboost_v1_fast,"
    "catboost(iter=1000,lr=0.05,depth=6,l2=8.0,min_data_in_leaf=20,subsample=0.8,loss=MAE,log1p)"
)
CATBOOST_WEIGHT = 0.25


def find_project_root(start_path: Path) -> Path:
    for candidate in (start_path, *start_path.parents):
        if (candidate / "dataset" / "train.json").exists() and (candidate / "experiments").exists():
            return candidate
    raise RuntimeError("Could not locate project root from experiment path")


def load_module(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import experiment module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fast_catboost_builder():
    return CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=8.0,
        min_data_in_leaf=20,
        bootstrap_type="Bernoulli",
        subsample=0.8,
        random_seed=42,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )


def fit_predict(train_records, validation_records):
    project_root = find_project_root(Path(__file__).resolve())
    xgb_module = load_module(
        "blend_v3_xgb_v12_base",
        project_root / "experiments" / "xgboost_v12" / "best_experiment.py",
    )
    cat_module = load_module(
        "blend_v3_catboost_base",
        project_root / "experiments" / "catboost_v1" / "current_experiment.py",
    )
    cat_module.build_model = fast_catboost_builder

    xgb_predictions = np.asarray(xgb_module.fit_predict(train_records, validation_records), dtype=np.float64)
    cat_predictions = np.asarray(cat_module.fit_predict(train_records, validation_records), dtype=np.float64)
    return (1.0 - CATBOOST_WEIGHT) * xgb_predictions + CATBOOST_WEIGHT * cat_predictions
