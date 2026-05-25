# model-family-mae plugin

This is a student-built automation layer for the Tilburg university machine
learning challenge. The challenge target is French property transaction value
(`property_value`, EUR), the decision metric is 5-fold CV MAE, and the final
submission artifact is `predicted.zip` containing exactly one
`predicted.json` file.

The plugin exists to make model-family search repeatable. It turns ad hoc model
training into a small workflow: choose a family, create one controlled work
item, run the canonical evaluator, reflect the result into the ledgers, and
only then decide what to try next.

Architecturally, this is a pre-human candidate-training layer. The workflow can
coordinate experiments and produce evidence, but humans accept promotions and
turn accepted candidates into notebook packages for further hyperparameter
experimentation, audit, and final submission artifact generation.

## What It Automates

- Tracks each model family under `experiments/<family>/`.
- Creates isolated work items so each run has its own source copy and logs.
- Runs the challenge CV harness with `KFold(n_splits=5, shuffle=True, random_state=42)`.
- Records canonical results in family and cross-family ledgers.
- Enforces reflection before the next modeling decision.
- Separates model search from final submission artifact creation.
- Packages accepted winners as notebooks with colocated prediction files.

## Architecture

- `mfm-orchestrator`: session inventory, active-family coordination, and user-facing status.
- `mfm-planner`: stage gates and one-knob work-item creation.
- `mfm-analysis`: optional train-only feature diagnostics that suggest next hypothesis units.
- `mfm-worker`: exactly one isolated CV run.
- `mfm-reflector`: canonical family/global `results.tsv`, `iteration_log.md`, and `state.json` updates.
- `mfm-promoter`: confirmation checks and promotable-candidate reports.

`model-family-mae` remains as a compatibility wrapper for older prompts and
routes to the focused skills.

## Install Surface

The plugin manifest lives at:

```text
plugins/model-family-mae/.codex-plugin/plugin.json
plugins/model-family-mae/.claude-plugin/plugin.json
```

If this repository uses a local marketplace file, register the plugin there and
reload plugin discovery:

```text
.agents/plugins/marketplace.json
.claude/plugins/marketplace.json
```

## End-To-End Workflow

Run commands from the repository root. The path contains spaces on Windows, so
quote script paths in PowerShell.

1. Inspect the current search state:

```powershell
python "plugins/model-family-mae/scripts/mfm_cli.py" inventory
```

2. Initialize a model family if it does not exist:

```powershell
python "plugins/model-family-mae/scripts/mfm_cli.py" init "xgboost"
```

3. Optionally run train-only diagnostics to choose a hypothesis:

```powershell
python "plugins/model-family-mae/scripts/mfm_cli.py" analyze --family "xgboost"
python "plugins/model-family-mae/scripts/mfm_cli.py" analyze --family "ridge" --method "poly-prune-lite"
```

`analyze` is advisory. It reads `dataset/train.json` only and never writes a
decision result.

4. Plan one isolated work item:

```powershell
python "plugins/model-family-mae/scripts/mfm_cli.py" plan --family "xgboost" --feature-lane "<lane>" --write
```

5. Run the canonical evaluator:

```powershell
python "plugins/model-family-mae/scripts/mfm_cli.py" run "experiments/xgboost/work_items/<run_id>.json"
```

6. Reflect the result before making another decision:

```powershell
python "plugins/model-family-mae/scripts/mfm_cli.py" reflect "experiments/xgboost/runs/<run_id>/result.json"
```

7. For a confirmed finalist, request a promotion report:

```powershell
python "plugins/model-family-mae/scripts/mfm_cli.py" promote "xgboost" --run-id "<confirmed_run_id>"
```

8. After human acceptance, create the final notebook package:

```powershell
python "plugins/model-family-mae/scripts/mfm_cli.py" final-notebook "xgboost" --run-id "<accepted_run_id>" --model-name "xgboost"
```

The notebook package is the reproducibility and tracking artifact. It is not
created during ordinary search unless a human accepts the promotion report. This
is the handoff from automated search to human notebook work.

## Search Rules

- Use one knob per iteration. Multi-knob candidates need explicit ablation
  evidence before promotion.
- Do not inspect `dataset/test.json` during feature selection, tuning, clipping,
  category coverage checks, or promotion decisions.
- Keep preprocessing fold-safe: fit imputers, encoders, target statistics,
  clipping bounds, and blend weights inside each training fold.
- Treat within-noise improvements as ties, not wins.
- Confirm finalists with a second seed before promotion.
- Keep the canonical evaluator as the decision path; notebook holdout metrics
  are supporting context only.

## Directory Layout

```text
experiments/
  results.tsv                # reflected runs across all families

experiments/<family>/
  state.json
  experiment.py              # initializer seed copy for compatibility
  current_experiment.py      # family anchor source for new work items
  best_experiment.py         # best-known checkpoint, not a promotion target
  results.tsv
  notes.md
  iteration_log.md
  work_items/
    <run_id>.json
  runs/
    <run_id>/
      experiment.py
      result.json
      stdout.log
      stderr.log
  notebooks/                 # only after human acceptance
    <model_name>/
      <model_name>.ipynb
      experiment.py
      predicted.json         # only after final notebook generation/run
      predicted.zip          # zip has one entry named predicted.json
```

Workers do not edit `current_experiment.py` or `best_experiment.py`. A work item
may prepare an isolated run copy, and `mfm_cli.py run` preserves that copy unless
`--overwrite-experiment` is set intentionally.

## Promotion And Final Notebooks

Promotion is explicit: `mfm-promoter` must name a reflected confirmation run
with `--run-id`. It never infers the candidate from `best_experiment.py`.

`mfm_cli.py promote` is the plugin's promotion report step. It validates the
candidate evidence and returns the run id, experiment path, CV evidence, and
next human-review step. It does not write prediction artifacts, replace the
top-level champion, or register a DagsHub/MLflow run.

This boundary is deliberate: the plugin prepares the candidate and its evidence;
the human decides whether that evidence becomes a notebook-backed accepted
model.

If the human accepts the candidate as the new winner, package it with
`mfm_cli.py final-notebook`. The accepted package lives at:

```text
experiments/<family>/notebooks/<model_name>/
```

That directory contains the notebook, a copied `experiment.py`, and any
`predicted.json`/`predicted.zip` created by that notebook or copied from legacy
accepted artifacts. This is the pattern used by `xgboost_v5` and the standard
for future accepted models. The notebook is the right place for human follow-up
tuning around an accepted recipe.

Prediction files should not be left at the family root. The accepted notebook
generates:

```text
experiments/<family>/notebooks/<model_name>/predicted.json
experiments/<family>/notebooks/<model_name>/predicted.zip
```

The zip archive must contain exactly one entry named `predicted.json`.

## Stable Assets

The top-level CLI is the preferred workflow surface. These lower-level assets
remain available for compatibility and direct inspection:

```text
scripts/init_family.py
scripts/eval_family.py
templates/
references/
```

Feature/preprocessing work items can include `change_kind`, `hypothesis_unit`,
`feature_group`, and `anchor_run_id`; see
`references/feature_search_space.md`.

## Hook

`hooks/log_eval.ps1` records evaluator and `mfm_cli.py run` invocations to:

```text
experiments/_mfm_hook.log
```

The hook is audit-only. Reflection and state changes still require
`mfm_cli.py reflect`.
