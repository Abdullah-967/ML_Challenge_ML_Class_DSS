"""Post-review final notebook and prediction artifact packaging."""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

from mfm_experiment import TARGET_KEY, load_experiment, load_json, normalize_predictions
from mfm_io import family_dir, read_json, relative_to_root


def create_final_notebook(
    root: Path,
    family: str,
    run_id: str | None = None,
    model_name: str | None = None,
    copy_existing_artifacts: bool = False,
    move_existing_artifacts: bool = False,
    write_predictions: bool = False,
) -> dict[str, str]:
    """Create experiments/<family>/notebooks/<model>/ with a final notebook package."""
    if copy_existing_artifacts and move_existing_artifacts:
        raise SystemExit("Choose only one of copy_existing_artifacts or move_existing_artifacts")

    fdir = family_dir(root, family)
    if not fdir.exists():
        raise SystemExit(f"Family does not exist: {fdir}")

    safe_model_name = safe_name(model_name or family)
    out_dir = fdir / "notebooks" / safe_model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    result = read_result(fdir, run_id) if run_id else None
    source_experiment = resolve_source_experiment(root, fdir, result)
    packaged_experiment = out_dir / "experiment.py"
    shutil.copyfile(source_experiment, packaged_experiment)

    notebook_path = out_dir / f"{safe_model_name}.ipynb"
    existing_notebook = fdir / f"{safe_model_name}.ipynb"
    if result is None and existing_notebook.exists():
        copy_existing_notebook(existing_notebook, notebook_path, family, safe_model_name)
    else:
        write_notebook(notebook_path, family, safe_model_name, result, packaged_experiment)

    prediction_json = out_dir / "predicted.json"
    prediction_zip = out_dir / "predicted.zip"
    if move_existing_artifacts:
        move_prediction_artifacts(fdir, prediction_json, prediction_zip)
    elif copy_existing_artifacts:
        copy_prediction_artifacts(fdir, prediction_json, prediction_zip)
    elif write_predictions:
        generate_prediction_artifacts(root, packaged_experiment, prediction_json, prediction_zip)

    payload = {
        "family": family,
        "model_name": safe_model_name,
        "output_dir": relative_to_root(out_dir, root),
        "notebook": relative_to_root(notebook_path, root),
        "experiment": relative_to_root(packaged_experiment, root),
    }
    if prediction_json.exists():
        payload["prediction_json"] = relative_to_root(prediction_json, root)
    if prediction_zip.exists():
        payload["prediction_zip"] = relative_to_root(prediction_zip, root)
    return payload


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_ -]+", "_", value).strip().lower()
    cleaned = re.sub(r"[\s-]+", "_", cleaned).strip("_")
    if not cleaned:
        raise SystemExit("Model name cannot be empty")
    return cleaned


def read_result(fdir: Path, run_id: str | None) -> dict[str, Any]:
    result_path = fdir / "runs" / str(run_id) / "result.json"
    if not result_path.exists():
        raise SystemExit(f"Run result does not exist: {result_path}")
    result = read_json(result_path)
    if result.get("status") != "completed":
        raise SystemExit(f"Run {run_id} is not completed: {result.get('status')}")
    return result


def resolve_source_experiment(root: Path, fdir: Path, result: dict[str, Any] | None) -> Path:
    if result:
        recorded = result.get("experiment")
        if recorded:
            candidate = root / str(recorded)
            if candidate.exists():
                return candidate
        run_id = str(result["run_id"])
        candidate = fdir / "runs" / run_id / "experiment.py"
        if candidate.exists():
            return candidate
        raise SystemExit(f"Run {run_id} does not have an experiment.py")

    for name in ("best_experiment.py", "current_experiment.py", "experiment.py"):
        candidate = fdir / name
        if candidate.exists():
            return candidate
    raise SystemExit(f"No experiment source found under {fdir}")


def copy_prediction_artifacts(fdir: Path, prediction_json: Path, prediction_zip: Path) -> None:
    source_json = fdir / "predicted.json"
    source_zip = fdir / "predicted.zip"
    if not source_json.exists() or not source_zip.exists():
        raise SystemExit(f"Existing predicted.json/predicted.zip not found under {fdir}")
    shutil.copyfile(source_json, prediction_json)
    shutil.copyfile(source_zip, prediction_zip)


def move_prediction_artifacts(fdir: Path, prediction_json: Path, prediction_zip: Path) -> None:
    source_json = fdir / "predicted.json"
    source_zip = fdir / "predicted.zip"
    if not source_json.exists() or not source_zip.exists():
        raise SystemExit(f"Existing predicted.json/predicted.zip not found under {fdir}")
    prediction_json.unlink(missing_ok=True)
    prediction_zip.unlink(missing_ok=True)
    shutil.move(str(source_json), prediction_json)
    shutil.move(str(source_zip), prediction_zip)


def generate_prediction_artifacts(
    root: Path,
    experiment_path: Path,
    prediction_json: Path,
    prediction_zip: Path,
) -> None:
    train_path = root / "dataset" / "train.json"
    test_path = root / "dataset" / "test.json"
    if not train_path.exists() or not test_path.exists():
        raise SystemExit("dataset/train.json and dataset/test.json are required")

    module = load_experiment(experiment_path)
    train_records = load_json(train_path)
    test_records = load_json(test_path)
    predictions = normalize_predictions(module.fit_predict(train_records, test_records))
    if len(predictions) != len(test_records):
        raise SystemExit(
            f"fit_predict returned {len(predictions)} predictions for {len(test_records)} test records"
        )

    rows = [{TARGET_KEY: float(value)} for value in predictions]
    with prediction_json.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
    with zipfile.ZipFile(prediction_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(prediction_json, arcname="predicted.json")


def write_notebook(
    notebook_path: Path,
    family: str,
    model_name: str,
    result: dict[str, Any] | None,
    experiment_path: Path,
) -> None:
    run_id = result.get("run_id", "") if result else ""
    feature_lane = result.get("feature_lane", "") if result else ""
    params_summary = result.get("params_summary", "") if result else ""
    description = result.get("description", "") if result else ""
    cv_mae = result.get("cv_mae", "") if result else ""
    cv_std = result.get("cv_mae_std", "") if result else ""
    experiment_source = experiment_path.read_text(encoding="utf-8")
    cells = [
        markdown_cell(
            f"# {model_name} -- final notebook\n\n"
            f"Final notebook for the **{family}** model family from the "
            "`model-family-mae` workflow.\n\n"
            "**Recipe source**\n"
            f"- **Run ID**: `{run_id or 'family source'}`\n"
            f"- **Feature lane**: `{feature_lane or 'n/a'}`\n"
            f"- **Params summary**: `{params_summary or 'n/a'}`\n"
            f"- **Canonical CV MAE**: `{cv_mae or 'n/a'}`\n"
            f"- **Canonical CV MAE std**: `{cv_std or 'n/a'}`\n\n"
            f"{description or 'This notebook preserves the human-reviewed recipe and writes final prediction artifacts.'}\n\n"
            "**Structure**: setup/constants, feature/model helpers, holdout validation, "
            "canonical 5-fold CV, full-data test prediction artifact writing, and summary."
        ),
        code_cell(
            "# Setup, project paths, and constants\n"
            "import importlib.util\n"
            "import json\n"
            "import zipfile\n"
            "from contextlib import nullcontext\n"
            "from pathlib import Path\n\n"
            "import numpy as np\n"
            "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n"
            "from sklearn.model_selection import KFold, train_test_split\n\n"
            "try:\n"
            "    import dagshub\n"
            "    import mlflow\n"
            "    import mlflow.sklearn\n"
            "    dagshub.init(repo_owner='abdul.aldalali', repo_name='ML_Challenge_ML_Class_DSS', mlflow=True)\n"
            f"    mlflow.set_experiment('{model_name.replace('_', '-')}')\n"
            "    MLFLOW_AVAILABLE = True\n"
            "except Exception as exc:\n"
            "    print(f'MLflow logging unavailable: {exc}')\n"
            "    mlflow = None\n"
            "    MLFLOW_AVAILABLE = False\n\n"
            "cwd = Path.cwd()\n"
            "if (cwd / 'dataset').exists():\n"
            "    PROJECT_ROOT = cwd\n"
            "elif (cwd.parent / 'dataset').exists():\n"
            "    PROJECT_ROOT = cwd.parent\n"
            "elif (cwd.parent.parent / 'dataset').exists():\n"
            "    PROJECT_ROOT = cwd.parent.parent\n"
            "else:\n"
            "    raise FileNotFoundError('Could not find project root containing dataset/')\n\n"
            "TARGET_KEY = 'property_value'\n"
            f"EXPERIMENT_NAME = '{model_name}'\n"
            f"FAMILY = '{family}'\n"
            f"RUN_ID = '{run_id}'\n"
            f"CANONICAL_CV_MAE = {repr(cv_mae)}\n"
            f"CANONICAL_CV_MAE_STD = {repr(cv_std)}\n"
            "OUTPUT_DIR = PROJECT_ROOT / 'experiments' / FAMILY / 'notebooks' / EXPERIMENT_NAME\n"
            "DATASET_DIR = PROJECT_ROOT / 'dataset'\n"
            "TRAIN_PATH = PROJECT_ROOT / 'dataset' / 'train.json'\n"
            "TEST_PATH = PROJECT_ROOT / 'dataset' / 'test.json'\n"
            "PREDICTION_JSON_PATH = OUTPUT_DIR / 'predicted.json'\n"
            "PREDICTION_ZIP_PATH = OUTPUT_DIR / 'predicted.zip'\n"
            "VALIDATION_SIZE = 0.2\n"
            "RANDOM_STATE = 42\n"
            "CV_FOLDS = 5\n"
        ),
        code_cell(
            "# Feature and model helpers copied from the accepted run experiment.py\n"
            f"{experiment_source}"
        ),
        code_cell(
            "# Data helpers and evaluation/prediction run\n"
            "def load_json(path):\n"
            "    with open(path, 'r', encoding='utf-8') as handle:\n"
            "        return json.load(handle)\n\n"
            "def make_target_array(records):\n"
            "    return np.array([record[TARGET_KEY] for record in records], dtype=np.float64)\n\n"
            "def normalize_predictions(predictions):\n"
            "    if isinstance(predictions, list) and predictions and isinstance(predictions[0], dict):\n"
            "        predictions = [row[TARGET_KEY] for row in predictions]\n"
            "    values = np.asarray(predictions, dtype=np.float64).reshape(-1)\n"
            "    if not np.isfinite(values).all():\n"
            "        raise ValueError('Predictions contain NaN or infinite values')\n"
            "    return values\n\n"
            "def log_param(key, value):\n"
            "    if MLFLOW_AVAILABLE:\n"
            "        mlflow.log_param(key, value)\n\n"
            "def log_metric(key, value):\n"
            "    if MLFLOW_AVAILABLE:\n"
            "        mlflow.log_metric(key, value)\n\n"
            "def log_artifact(path):\n"
            "    if MLFLOW_AVAILABLE:\n"
            "        mlflow.log_artifact(str(path))\n\n"
            "train_records = load_json(TRAIN_PATH)\n"
            "test_records = load_json(TEST_PATH)\n\n"
            "run_context = mlflow.start_run(run_name=EXPERIMENT_NAME) if MLFLOW_AVAILABLE else nullcontext()\n"
            "with run_context:\n"
            "    log_param('model_family', FAMILY)\n"
            "    log_param('run_id', RUN_ID)\n"
            "    log_param('canonical_cv_mae', CANONICAL_CV_MAE)\n"
            "    log_param('canonical_cv_mae_std', CANONICAL_CV_MAE_STD)\n"
            "    log_param('target', TARGET_KEY)\n"
            "    log_param('cv_folds', CV_FOLDS)\n"
            "    log_param('random_state', RANDOM_STATE)\n"
            "    log_metric('train_records', len(train_records))\n"
            "    log_metric('test_records', len(test_records))\n\n"
            "    print('Fitting 80/20 holdout...')\n"
            "    train_split, validation_records = train_test_split(\n"
            "        train_records, test_size=VALIDATION_SIZE, random_state=RANDOM_STATE\n"
            "    )\n"
            "    holdout_pred = normalize_predictions(fit_predict(train_split, validation_records))\n"
            "    validation_targets = make_target_array(validation_records)\n"
            "    validation_mae = float(mean_absolute_error(validation_targets, holdout_pred))\n"
            "    validation_rmse = float(np.sqrt(mean_squared_error(validation_targets, holdout_pred)))\n"
            "    validation_r2 = float(r2_score(validation_targets, holdout_pred))\n"
            "    log_metric('validation_mae', validation_mae)\n"
            "    log_metric('validation_rmse', validation_rmse)\n"
            "    log_metric('validation_r2', validation_r2)\n\n"
            "    print('Running 5-fold CV...')\n"
            "    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)\n"
            "    fold_maes = []\n"
            "    for fold, (tr_idx, vl_idx) in enumerate(kf.split(np.arange(len(train_records)))):\n"
            "        fold_train = [train_records[i] for i in tr_idx]\n"
            "        fold_val = [train_records[i] for i in vl_idx]\n"
            "        fold_pred = normalize_predictions(fit_predict(fold_train, fold_val))\n"
            "        fold_mae = float(mean_absolute_error(make_target_array(fold_val), fold_pred))\n"
            "        fold_maes.append(fold_mae)\n"
            "        log_metric(f'cv_fold_{fold}_mae', fold_mae)\n"
            "        print(f'  fold_{fold}_mae: {fold_mae:,.4f}')\n\n"
            "    cv_mae = float(np.mean(fold_maes))\n"
            "    cv_mae_std = float(np.std(fold_maes, ddof=0))\n"
            "    log_metric('cv_mae', cv_mae)\n"
            "    log_metric('cv_mae_std', cv_mae_std)\n\n"
            "    print('Training final model on full data and predicting test set...')\n"
            "    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n"
            "    test_pred = normalize_predictions(fit_predict(train_records, test_records))\n"
            "    predictions = [{TARGET_KEY: float(value)} for value in test_pred]\n"
            "    with open(PREDICTION_JSON_PATH, 'w', encoding='utf-8') as handle:\n"
            "        json.dump(predictions, handle, indent=2)\n"
            "    with zipfile.ZipFile(PREDICTION_ZIP_PATH, 'w', compression=zipfile.ZIP_DEFLATED) as archive:\n"
            "        archive.write(PREDICTION_JSON_PATH, arcname='predicted.json')\n"
            "    log_metric('prediction_count', len(predictions))\n"
            "    log_artifact(PREDICTION_JSON_PATH)\n"
            "    log_artifact(PREDICTION_ZIP_PATH)\n\n"
            "print()\n"
            "print(f'Validation MAE (holdout):  {validation_mae:,.2f}')\n"
            "print(f'Validation RMSE (holdout): {validation_rmse:,.2f}')\n"
            "print(f'Validation R2 (holdout):   {validation_r2:.4f}')\n"
            "print(f'5-fold CV MAE:             {cv_mae:,.2f} (std {cv_mae_std:,.2f})')\n"
            "print(f'Wrote {len(predictions)} predictions to {PREDICTION_ZIP_PATH}')\n"
        ),
        code_cell(
            "# Summary\n"
            "{\n"
            "    'experiment': EXPERIMENT_NAME,\n"
            "    'family': FAMILY,\n"
            "    'run_id': RUN_ID,\n"
            "    'canonical_cv_mae': CANONICAL_CV_MAE,\n"
            "    'canonical_cv_mae_std': CANONICAL_CV_MAE_STD,\n"
            "    'validation_mae': validation_mae,\n"
            "    'validation_rmse': validation_rmse,\n"
            "    'validation_r2': validation_r2,\n"
            "    'cv_mae': cv_mae,\n"
            "    'cv_mae_std': cv_mae_std,\n"
            "    'prediction_json': str(PREDICTION_JSON_PATH),\n"
            "    'prediction_zip': str(PREDICTION_ZIP_PATH),\n"
            "}\n"
        ),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with notebook_path.open("w", encoding="utf-8") as handle:
        json.dump(notebook, handle, indent=2)


def copy_existing_notebook(source_path: Path, notebook_path: Path, family: str, model_name: str) -> None:
    with source_path.open("r", encoding="utf-8") as handle:
        notebook = json.load(handle)
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        for quote in ('"', "'"):
            source = source.replace(
                f"EXPERIMENT_NAME = {quote}{model_name}{quote}\n"
                f"EXPERIMENT_DIR = PROJECT_ROOT / {quote}experiments{quote} / EXPERIMENT_NAME",
                f"EXPERIMENT_NAME = {quote}{model_name}{quote}\n"
                f"FAMILY = {quote}{family}{quote}\n"
                f"EXPERIMENT_DIR = PROJECT_ROOT / {quote}experiments{quote} / FAMILY / {quote}notebooks{quote} / EXPERIMENT_NAME",
            )
            source = source.replace(
                f"ROOT_PREDICTION_JSON_PATH = PROJECT_ROOT / {quote}predicted.json{quote}",
                "ROOT_PREDICTION_JSON_PATH = PREDICTION_JSON_PATH",
            )
            source = source.replace(
                f"ROOT_PREDICTION_ZIP_PATH = PROJECT_ROOT / {quote}predicted.zip{quote}",
                "ROOT_PREDICTION_ZIP_PATH = PREDICTION_ZIP_PATH",
            )
        cell["source"] = source.splitlines(keepends=True)
        cell["execution_count"] = None
        cell["outputs"] = []
    with notebook_path.open("w", encoding="utf-8") as handle:
        json.dump(notebook, handle, indent=2)


def markdown_cell(source: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code_cell(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }
