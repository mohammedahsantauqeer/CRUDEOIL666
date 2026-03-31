# Module 3 Diagnosis and Repair Log

## Initial failures

- LSTM aggregate metrics were catastrophically bad: RMSE about 0.062 and R2 about -3.45.
- XGBoost was effectively tied with GARCH and had no supply-chain feature in the top 5 SHAP rankings.
- The ensemble sometimes degraded versus the best individual model.

## Diagnosis evidence

### LSTM

- Prediction scale check showed LSTM predictions were not in z-score space, so the target was not accidentally scaled by the feature scaler.
- Code trace confirmed `StandardScaler` was fitted on `X_train_fit` only in [module3_models/rolling_window.py](module3_models/rolling_window.py).
- Sequence alignment checks confirmed `create_sequences()` targets `y[i]`, not `y[i - 1]`, so there was no off-by-one leakage bug in [module3_models/models/lstm_model.py](module3_models/models/lstm_model.py).
- Test-context checks confirmed LSTM produced the same dates and counts as XGBoost for all folds.
- A repeated one-fold probe showed strong instability under the previous architecture and live settings.
- The live runner had been capped to `lstm_epochs=10`, which was materially worse than a repaired one-fold run.

### XGBoost

- Overfitting diagnostics on the first 10 folds showed average test/train RMSE ratio about 1.21, which did not support a severe tree-overfit explanation.
- Weekly/monthly change features were highly sparse under the original encoding, with zero rates around 79% to 95%.
- After re-encoding, `inventory_change_wow` entered the SHAP top 10, confirming the sparse encoding had been suppressing supply-chain signal.

### Ensemble

- Validation-optimized blending could still assign non-trivial weight to LSTM despite weak validation reliability.
- The original optimizer had no guardrail against producing a blend worse than XGBoost alone.

## Repairs applied

### LSTM repairs

- Removed the artificial live-run 10-epoch cap from the first failed setup and replaced the CLI budget with 30 epochs in [module3_models/run_training.py](module3_models/run_training.py).
- Simplified and stabilized the network in [module3_models/models/lstm_model.py](module3_models/models/lstm_model.py):
  - smaller architecture (`32 -> 16 -> 8`)
  - removed batch normalization
  - added optimizer gradient clipping
  - seeded initialization
  - disabled batch shuffling
  - stored best validation loss rather than the last epoch loss
- Added a separate per-fold target scaler for the LSTM path only in [module3_models/rolling_window.py](module3_models/rolling_window.py), with inverse transformation back to raw-return space for validation and test predictions.

### XGBoost repairs

- Re-encoded sparse weekly/monthly change features in [module2_preprocessing/feature_engineer.py](module2_preprocessing/feature_engineer.py) so each day carries the latest observed change rather than zeros between release dates.
- Rebuilt [data/features.csv](data/features.csv) with the repaired encoding.
- Ran a bounded rolling hyperparameter search on the first 10 folds with [diagnostics/xgboost_search.py](diagnostics/xgboost_search.py).
- Applied the best parameter regime found by that search in [module3_models/models/xgboost_model.py](module3_models/models/xgboost_model.py): shallower trees, slower learning, lower subsample, lower column sample, and shorter early stopping.

### Ensemble repairs

- Constrained the optimizer in [module3_models/models/ensemble.py](module3_models/models/ensemble.py) to keep XGBoost weight at least 0.5.
- Added fallback logic so the ensemble uses pure XGBoost when the blended validation loss is not better.

## Final outcomes

- LSTM fixed:
  - RMSE improved from about 0.062 to about 0.0295
  - R2 improved from about -3.45 to about -0.019
  - directional accuracy improved to about 0.523
- Ensemble fixed:
  - final RMSE about 0.029334
  - better than XGBoost and better than LSTM
  - still slightly behind GARCH
- XGBoost partially improved:
  - repaired sparse feature encoding moved `inventory_change_wow` into the SHAP top 10
  - bounded search improved XGBoost slightly, but it still did not beat GARCH on the full 87-fold run
  - this remaining gap should be treated as a validated negative finding for the 1-day horizon, not an untested configuration issue

## Final status against the requested objectives

- Achieved: LSTM RMSE back in the same order of magnitude as the other models
- Achieved: LSTM R2 > -0.5
- Achieved: LSTM prediction scale is in the correct range
- Achieved: at least one supply-chain feature appears in SHAP top 10
- Achieved: ensemble RMSE <= min(XGBoost RMSE, LSTM RMSE)
- Not achieved after diagnosis, re-encoding, and bounded tuning: XGBoost RMSE <= GARCH RMSE and XGBoost R2 > 0

## Supporting scripts

- [diagnostics/module3_diagnosis.py](diagnostics/module3_diagnosis.py)
- [diagnostics/xgboost_search.py](diagnostics/xgboost_search.py)