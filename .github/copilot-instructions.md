# Copilot Instructions for this Repo

This repo is a Flower federated learning app using scikit-learn (LogisticRegression) with a simple CSV-based dataset and optional SHAP analysis scripts.

## Architecture Overview
- **Runtime & Config:** Driven by `pyproject.toml` under `[tool.flwr.*]`.
  - `serverapp`: `dementia.server_app:app`
  - `clientapp`: `dementia.client_app:app`
  - Key run config: `num-server-rounds`, `penalty`, `local-epochs`.
- **Server side:** `dementia/dementia/server_app.py`
  - Builds a `FedAvg` strategy, starts rounds, then saves final sklearn model to `logreg_model.pkl` via `joblib.dump`.
  - Uses helpers from `dementia/dementia/task.py` to create, read, and set model params.
- **Client side:** `dementia/dementia/client_app.py`
  - Implements `@app.train()` and `@app.evaluate()` using local partitioned data from `task.load_data`.
  - Returns `ArrayRecord` of model params and `MetricRecord` for metrics (log loss, accuracy, precision, recall, f1).
- **Model & Data:** `dementia/dementia/task.py`
  - CSV source: `dementia/data/oasis_longitudinal_demographics-8d83e569fa2e2d30.csv`.
  - Preprocessing: drops NA, skips first two rows, label-encodes target (Diagnosis), one-hot encodes two categorical columns `M/F` and `Hand` (feature indices 2 and 3 after target removal), concatenates numeric + encoded features.
  - Feature columns used (after removing target `Group`): `Visit`, `MR Delay`, `M/F`, `Hand`, `Age`, `EDUC`, `SES`, `MMSE`, `CDR`, `eTIV`, `nWBV`, `ASF`.
  - Partitioning: manual IID split by contiguous ranges, then 80/20 train/test split per partition.
  - Model: `LogisticRegression(penalty=<from config>, max_iter=<local-epochs>, warm_start=True)`.
  - Params API: `get_model_params`, `set_model_params`, `set_initial_params` (no-op by design).
- **SHAP Exploration (non-federated):** `dementia/brute/shap_explainer.py`
  - Loads `merged_forest_model.joblib` (external artifact), computes SHAP via `shap.TreeExplainer`, prints per-feature impacts. Not part of Flower runtime.

## Developer Workflows
- **Install (editable) and run local simulation:**
  ```bash
  pip install -e .
  flwr run .
  ```
- **Tuning via `pyproject.toml`:**
  - Adjust `[tool.flwr.app.config]` values; they are surfaced in `Context.run_config` (e.g., `penalty`, `local-epochs`, `num-server-rounds`).
  - Change federation (simulation vs remote) under `[tool.flwr.federations.*]`.
- **Artifacts:**
  - Server writes final model to `logreg_model.pkl` in repo root.
  - SHAP script expects `merged_forest_model.joblib` at repo root.

## Project-Specific Conventions
- **Param handling:**
  - `set_initial_params(model)` is intentionally a no-op. Do not reintroduce coefficient bootstrapping; the training updates will populate sklearn coefficients.
  - `get_model_params` returns `[coef_, intercept_]` if present; otherwise empty list on round 0.
  - `set_model_params` is defensive: ignores empty params; sets `coef_` and `intercept_` when provided.
- **Data preprocessing:**
  - The target column is the 3rd column of the CSV; features start at 4th column onward.
  - Categorical feature indices within the feature matrix are `[2, 3]` (after target removal); numeric indices are the rest.
  - One-hot encoding uses `OneHotEncoder(sparse_output=False, handle_unknown='ignore')`.
- **Partitioning:**
  - Manual IID splits per `num-partitions` and `partition-id` using contiguous slices, not `flwr_datasets`.

## Integration Points & Extensions
- **Flower API usage:**
  - Server uses `FedAvg(fraction_train=1.0, fraction_evaluate=1.0)` with `ArrayRecord` for parameter exchange.
  - Client builds `RecordDict({"arrays": ArrayRecord, "metrics": MetricRecord})` for training replies; evaluation returns metrics only.
- **Where to add features:**
  - New metrics: extend metric dicts in `client_app.py`.
  - Alternative models: implement in `task.get_model`, ensure `get/set_model_params` work with the model (e.g., `RandomForestClassifier` won’t expose `coef_`).
  - Different preprocessing: modify `task.load_partition` and keep train/test split semantics intact.

## Examples
- **Change to L1 penalty and 5 local epochs:** update `pyproject.toml`:
  ```toml
  [tool.flwr.app.config]
  num-server-rounds = 5
  penalty = "l1"
  local-epochs = 5
  ```
- **Log extra metrics:** in `client_app.py` `evaluate`, compute and add `roc_auc` (for binary or one-vs-rest) while preserving the `RecordDict` response.

## Gotchas
- `local-epochs` maps directly to `LogisticRegression.max_iter`; low values can trigger convergence warnings (suppressed in `train`).
- Paths in scripts assume repo root execution; SHAP script uses a different CSV path (`dementia/dementia/data/...`) than `task.py` (`dementia/data/...`). Verify before running scripts directly.
- Switching models requires revisiting param exchange (`coef_`/`intercept_`) and saving logic in `server_app.py`.
