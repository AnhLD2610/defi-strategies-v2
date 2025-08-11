### XGBoost Model Evaluation

- **Dataset**: 45 samples, 17 features
- **Split**: 36 train / 9 test (time-ordered)

- **Baseline model (default hyperparameters)**:
  - **Train**: MSE 0.000000, MAE 0.000367, R² 0.9958
  - **Test**: MSE 0.000105, MAE 0.008130, R² 0.0529

- **Cross-validation (train set, 5-fold, R²)**:
  - **Mean R²**: -0.8735

- **Hyperparameter tuning (GridSearchCV, 3-fold)**:
  - **Best params**: {'colsample_bytree': 0.8, 'learning_rate': 0.2, 'max_depth': 4, 'n_estimators': 100, 'subsample': 0.8}
  - **Best CV R²**: 0.0459
  - **Best model (test)**: R² -0.0264, MSE 0.000113

- **Test error summary (best model)**:
  - **MAE**: 0.008341
  - **Mean Percentage Error**: -9.60%
  - **Max |Error|**: 0.017964
  - **Min |Error|**: 0.000462
