import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load the data
print("Loading data...")
df = pd.read_csv("output.csv")
print(f"Data shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print("\nFirst few rows:")
print(df.head())

# Data preprocessing
print("\n=== Data Preprocessing ===")

# Check for missing values
print("Missing values:")
print(df.isnull().sum())

# Check data types
print("\nData types:")
print(df.dtypes)

# Basic statistics
print("\nBasic statistics:")
print(df.describe())

# Feature engineering
print("\n=== Feature Engineering ===")

# Create lag features for time series
df['underlyingApy_lag1'] = df['underlyingApy'].shift(1)
df['underlyingApy_lag2'] = df['underlyingApy'].shift(2)
df['baseApy_lag1'] = df['baseApy'].shift(1)
df['maxApy_lag1'] = df['maxApy'].shift(1)
df['tvl_lag1'] = df['tvl'].shift(1)

# Create rolling mean features
df['underlyingApy_rolling_mean_3'] = df['underlyingApy'].rolling(window=3, min_periods=1).mean()
df['baseApy_rolling_mean_3'] = df['baseApy'].rolling(window=3, min_periods=1).mean()
df['maxApy_rolling_mean_3'] = df['maxApy'].rolling(window=3, min_periods=1).mean()

# Create volatility features
df['underlyingApy_volatility'] = df['underlyingApy'].rolling(window=3, min_periods=1).std()
df['baseApy_volatility'] = df['baseApy'].rolling(window=3, min_periods=1).std()

# Create ratio features
df['max_to_base_ratio'] = df['maxApy'] / (df['baseApy'] + 1e-8)
df['underlying_to_base_ratio'] = df['underlyingApy'] / (df['baseApy'] + 1e-8)

# Drop rows with NaN values (from lag features)
df_clean = df.dropna().reset_index(drop=True)

print(f"Data shape after feature engineering: {df_clean.shape}")

# Feature selection
feature_columns = [
    'maxApy', 'baseApy', 'underlyingApy', 'impliedApy', 'tvl',
    'underlyingApy_lag1', 'underlyingApy_lag2', 'baseApy_lag1', 
    'maxApy_lag1', 'tvl_lag1',
    'underlyingApy_rolling_mean_3', 'baseApy_rolling_mean_3', 
    'maxApy_rolling_mean_3',
    'underlyingApy_volatility', 'baseApy_volatility',
    'max_to_base_ratio', 'underlying_to_base_ratio'
]

target_column = 'groundtruth'

# Prepare features and target
X = df_clean[feature_columns]
y = df_clean[target_column]

print(f"\nFeature matrix shape: {X.shape}")
print(f"Target vector shape: {y.shape}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for feature names
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_columns)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=feature_columns)

# XGBoost model training
print("\n=== XGBoost Model Training ===")

# Initialize XGBoost model
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    random_state=42,
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8
)

# Train the model
print("Training XGBoost model...")
xgb_model.fit(
    X_train_scaled_df, y_train,
    eval_set=[(X_test_scaled_df, y_test)],
    verbose=True
)

# Make predictions
y_pred_train = xgb_model.predict(X_train_scaled_df)
y_pred_test = xgb_model.predict(X_test_scaled_df)

# Model evaluation
print("\n=== Model Evaluation ===")

# Training set metrics
train_mse = mean_squared_error(y_train, y_pred_train)
train_mae = mean_absolute_error(y_train, y_pred_train)
train_r2 = r2_score(y_train, y_pred_train)

# Test set metrics
test_mse = mean_squared_error(y_test, y_pred_test)
test_mae = mean_absolute_error(y_test, y_pred_test)
test_r2 = r2_score(y_test, y_pred_test)

print(f"Training Set:")
print(f"  MSE: {train_mse:.6f}")
print(f"  MAE: {train_mae:.6f}")
print(f"  R²: {train_r2:.6f}")

print(f"\nTest Set:")
print(f"  MSE: {test_mse:.6f}")
print(f"  MAE: {test_mae:.6f}")
print(f"  R²: {test_r2:.6f}")

# Cross-validation
print("\n=== Cross-Validation ===")
cv_scores = cross_val_score(xgb_model, X_train_scaled_df, y_train, cv=5, scoring='r2')
print(f"Cross-validation R² scores: {cv_scores}")
print(f"Mean CV R²: {cv_scores.mean():.6f} (+/- {cv_scores.std() * 2:.6f})")

# Feature importance
print("\n=== Feature Importance ===")
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

print("Top 10 most important features:")
print(feature_importance.head(10))

# Hyperparameter tuning with GridSearchCV
print("\n=== Hyperparameter Tuning ===")

# Define parameter grid
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [4, 6, 8],
    'learning_rate': [0.05, 0.1, 0.2],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0]
}

# Grid search
grid_search = GridSearchCV(
    xgb.XGBRegressor(objective='reg:squarederror', random_state=42),
    param_grid,
    cv=3,
    scoring='r2',
    n_jobs=-1,
    verbose=1
)

print("Performing grid search...")
grid_search.fit(X_train_scaled_df, y_train)

print(f"\nBest parameters: {grid_search.best_params_}")
print(f"Best cross-validation score: {grid_search.best_score_:.6f}")

# Train final model with best parameters
best_model = grid_search.best_estimator_
best_model.fit(X_train_scaled_df, y_train)

# Final predictions with best model
y_pred_best = best_model.predict(X_test_scaled_df)
best_test_r2 = r2_score(y_test, y_pred_best)
best_test_mse = mean_squared_error(y_test, y_pred_best)

print(f"\nBest model test R²: {best_test_r2:.6f}")
print(f"Best model test MSE: {best_test_mse:.6f}")

# Save the best model
import joblib
joblib.dump(best_model, 'best_xgboost_model.pkl')
joblib.dump(scaler, 'feature_scaler.pkl')

print("\n=== Model Saved ===")
print("Best model saved as: best_xgboost_model.pkl")
print("Feature scaler saved as: feature_scaler.pkl")

# Visualization
print("\n=== Creating Visualizations ===")

# Feature importance plot
plt.figure(figsize=(12, 8))
feature_importance_plot = feature_importance.head(15)
sns.barplot(data=feature_importance_plot, x='importance', y='feature')
plt.title('Top 15 Feature Importance')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()

# Actual vs Predicted plot
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_best, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Actual vs Predicted Values (Test Set)')
plt.tight_layout()
plt.savefig('actual_vs_predicted.png', dpi=300, bbox_inches='tight')
plt.close()

# Residuals plot
residuals = y_test - y_pred_best
plt.figure(figsize=(10, 6))
plt.scatter(y_pred_best, residuals, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residuals Plot')
plt.tight_layout()
plt.savefig('residuals_plot.png', dpi=300, bbox_inches='tight')
plt.close()

print("Visualizations saved:")
print("- feature_importance.png")
print("- actual_vs_predicted.png")
print("- residuals_plot.png")

# Summary
print("\n=== Training Summary ===")
print(f"Dataset size: {len(df_clean)} samples")
print(f"Number of features: {len(feature_columns)}")
print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Best model R² score: {best_test_r2:.6f}")
print(f"Model saved successfully!")

# Save feature importance to CSV
feature_importance.to_csv('feature_importance.csv', index=False)
print("Feature importance saved to: feature_importance.csv")

# Save test set with predictions to CSV
print("\n=== Saving Test Results ===")
test_results = pd.DataFrame({
    'date': df_clean.iloc[X_test.index]['date'],
    'actual_underlyingApy': y_test,
    'predicted_underlyingApy': y_pred_best,
    'maxApy': df_clean.iloc[X_test.index]['maxApy'],
    'baseApy': df_clean.iloc[X_test.index]['baseApy'],
    'underlyingApy': df_clean.iloc[X_test.index]['underlyingApy'],
    'impliedApy': df_clean.iloc[X_test.index]['impliedApy'],
    'tvl': df_clean.iloc[X_test.index]['tvl']
})

# Add prediction error columns
test_results['prediction_error'] = test_results['actual_underlyingApy'] - test_results['predicted_underlyingApy']
test_results['absolute_error'] = abs(test_results['prediction_error'])
test_results['percentage_error'] = (test_results['prediction_error'] / test_results['actual_underlyingApy']) * 100

# Save to CSV
test_results.to_csv('test_results_with_predictions.csv', index=False)
print("Test results with predictions saved to: test_results_with_predictions.csv")

# Display summary of test results
print(f"\nTest Results Summary:")
print(f"Mean Absolute Error: {test_results['absolute_error'].mean():.6f}")
print(f"Mean Percentage Error: {test_results['percentage_error'].mean():.2f}%")
print(f"Max Absolute Error: {test_results['absolute_error'].max():.6f}")
print(f"Min Absolute Error: {test_results['absolute_error'].min():.6f}")
