
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib


# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "dataset" / "train_prepared.csv"
TEST_PATH = BASE_DIR / "dataset" / "test_prepared.csv"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# Load datasets
train_data = pd.read_csv(TRAIN_PATH)
test_data = pd.read_csv(TEST_PATH)


# Separate features and target
target = "Appliances"

X_train = train_data.drop(columns=[target])
y_train = train_data[target]

X_test = test_data.drop(columns=[target])
y_test = test_data[target]


# Select the strongest single feature for Simple Linear Regression
correlations = X_train.corrwith(y_train).abs()

best_feature = correlations.idxmax()

print(f"\nSelected Feature for Simple Linear Regression: {best_feature}")


# Define models
models = {
    "Simple Linear Regression": LinearRegression(),

    "Multiple Linear Regression": LinearRegression(),

    "Extra Trees Regressor": ExtraTreesRegressor(
        n_estimators=500,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        max_depth=None,
        random_state=42,
        n_jobs=2
    )
}


# Train models and evaluate performance
results = []
predictions = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    if name == "Simple Linear Regression":

        model.fit(X_train[[best_feature]], y_train)

        y_pred = model.predict(X_test[[best_feature]])

    else:

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

    predictions[name] = y_pred

    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print(f"MAE: {mae:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2 Score: {r2:.4f}")


# Compare models
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE",
    ascending=True
)

print("\nModel Comparison:")
print(results_df.to_string(index=False))

results_df.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)


# Select the best model
best_model_name = results_df.iloc[0]["Model"]

best_model = models[best_model_name]

best_predictions = predictions[best_model_name]

print(f"\nBest Model: {best_model_name}")


# Save the best model
joblib.dump(
    best_model,
    RESULTS_DIR / "best_model.pkl"
)


# Predict a sample from the test dataset
new_sample = X_test.iloc[[0]]

if best_model_name == "Simple Linear Regression":

    new_prediction = best_model.predict(new_sample[[best_feature]])

else:

    new_prediction = best_model.predict(new_sample)

print("\nPrediction Example:")
print(f"Predicted Appliances Consumption: {new_prediction[0]:.2f} Wh")
print(f"Actual Appliances Consumption: {y_test.iloc[0]:.2f} Wh")


# Actual vs Predicted Visualization
plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.5
)

plt.xlabel("Actual Appliances Consumption (Wh)")
plt.ylabel("Predicted Appliances Consumption (Wh)")
plt.title(f"Actual vs Predicted - {best_model_name}")

plt.tight_layout()

plt.savefig(RESULTS_DIR / "actual_vs_predicted.png")

plt.close()


# Residual Analysis
residuals = y_test - best_predictions

plt.figure(figsize=(8, 6))

plt.scatter(
    best_predictions,
    residuals,
    alpha=0.5
)

plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted Appliances Consumption (Wh)")
plt.ylabel("Residuals")
plt.title(f"Residual Analysis - {best_model_name}")

plt.tight_layout()

plt.savefig(RESULTS_DIR / "residual_analysis.png")

plt.close()


print("\nAll tasks completed successfully!")
print(f"Results saved in: {RESULTS_DIR}")
