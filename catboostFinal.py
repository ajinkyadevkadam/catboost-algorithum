import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from catboost import CatBoostRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

# =========================================================
# 0. SAVE DIRECTORY
# =========================================================
SAVE_DIR = r"E:\UI CATBOOST\saved_models\basic_catboost"
os.makedirs(SAVE_DIR, exist_ok=True)

# =========================================================
# 1. LOAD DATA
# =========================================================
data = pd.read_csv("540 ML Models.csv")
data.columns = data.columns.str.strip()
data = data.apply(pd.to_numeric, errors="coerce")

# =========================================================
# 2. FEATURES & TARGETS (UNCHANGED)
# =========================================================
feature_cols = [
    "No of Storey",
    "Storey Height (m)",
    "Total Height (m)",
    "Dimension Along X",
    "Dimension Along Y",
    "GF Area (SQM)",
    "Total Area (SQM)",
    "Column Stiffness in X",
    "Column Stiffness in Y",
    "No of Columns X",
    "No of Columns Y",
    "Column Dimension in X",
    "Column Dimension in Y",
    "Beam Depth",
    "Beam Width",
    "Time Period Along X",
    "Time Period Along Y",
    "Seismic Zone Factor Value",
    "Soil Type",
    "Importance Factor"
]

target_cols = [
    "Base Shear Along X",
    "Base Shear Along Y",
    "Max Lateral Loads to Story (KN)",
    "Max Displacement X (mm)",
    "Max Displacement Y (mm)",
    "Interstory Drift Ratio Max X in microns",
    "Interstory Drift Ratio Max Y in microns"
]

# ✔ Correct NaN handling
data = data.dropna(subset=feature_cols + target_cols)

X = data[feature_cols]
y = data[target_cols]

# =========================================================
# 3. TRAIN–TEST SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Dataset split completed")
print("Training samples:", X_train.shape[0])
print("Testing samples :", X_test.shape[0])

# =========================================================
# 4. METRICS FUNCTION
# =========================================================
def metrics(y_true, y_pred):
    return (
        r2_score(y_true, y_pred),
        mean_squared_error(y_true, y_pred),
        np.sqrt(mean_squared_error(y_true, y_pred)),
        mean_absolute_error(y_true, y_pred)
    )

# =========================================================
# 5. BASIC CATBOOST TRAINING (UNCHANGED PURPOSE)
# =========================================================
basic_models = {}
train_preds = {}
test_preds = {}

for col in target_cols:
    model = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.1,
        loss_function="RMSE",
        verbose=False,
        random_seed=42
    )

    model.fit(X_train, y_train[col])

    train_preds[col] = model.predict(X_train)
    test_preds[col] = model.predict(X_test)

    basic_models[col] = model

# =========================================================
# 6. SAVE MODELS
# =========================================================
for col in target_cols:
    joblib.dump(
        basic_models[col],
        os.path.join(SAVE_DIR, f"basic_catboost_{col}.pkl")
    )

print("\nBasic CatBoost models saved successfully")

# =========================================================
# 7. SINGLE GLOBAL PERFORMANCE (ALL OUTPUTS)
# =========================================================
y_train_all = np.hstack([y_train[c].values for c in target_cols])
y_test_all  = np.hstack([y_test[c].values for c in target_cols])

train_pred_all = np.hstack([train_preds[c] for c in target_cols])
test_pred_all  = np.hstack([test_preds[c] for c in target_cols])

r2_tr, mse_tr, rmse_tr, mae_tr = metrics(y_train_all, train_pred_all)
r2_te, mse_te, rmse_te, mae_te = metrics(y_test_all, test_pred_all)

print("\nBASIC CATBOOST PERFORMANCE (SINGLE METRICS)")
print("=" * 80)
print("TRAIN → R²:", r2_tr, "MSE:", mse_tr, "RMSE:", rmse_tr, "MAE:", mae_tr)
print("TEST  → R²:", r2_te, "MSE:", mse_te, "RMSE:", rmse_te, "MAE:", mae_te)

# =========================================================
# 8A. ACTUAL vs PREDICTED (ALL OUTPUTS)
# =========================================================
plt.figure(figsize=(7, 7))
plt.scatter(y_test_all, test_pred_all)
plt.plot(
    [y_test_all.min(), y_test_all.max()],
    [y_test_all.min(), y_test_all.max()]
)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Basic CatBoost – Actual vs Predicted (All Outputs)")
plt.grid(True)
plt.show()

# =========================================================
# 8B. RESIDUAL PLOT (ALL OUTPUTS)
# =========================================================
residuals = y_test_all - test_pred_all

plt.figure(figsize=(7, 5))
plt.scatter(test_pred_all, residuals)
plt.axhline(0)
plt.xlabel("Predicted Values")
plt.ylabel("Residuals (Actual − Predicted)")
plt.title("Residual Plot – Basic CatBoost")
plt.grid(True)
plt.show()

# =========================================================
# 8C. TARGET-WISE ACTUAL vs PREDICTED
# =========================================================
for col in target_cols:
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test[col], test_preds[col])
    plt.plot(
        [y_test[col].min(), y_test[col].max()],
        [y_test[col].min(), y_test[col].max()]
    )
    plt.xlabel(f"Actual {col}")
    plt.ylabel(f"Predicted {col}")
    plt.title(f"Actual vs Predicted – {col}")
    plt.grid(True)
    plt.show()

# =========================================================
# 9. USER INPUT PREDICTION
# =========================================================
def predict_from_user():
    print("\nEnter input values:")

    values = [float(input(f"{c}: ")) for c in feature_cols]
    df = pd.DataFrame([values], columns=feature_cols)

    print("\nPredicted Seismic Parameters")
    print("=" * 70)

    for col in target_cols:
        model = joblib.load(
            os.path.join(SAVE_DIR, f"basic_catboost_{col}.pkl")
        )
        pred = model.predict(df)[0]
        print(f"{col}: {pred:.4f}")

# =========================================================
# 10. RUN LOOP
# =========================================================
while True:
    ch = input("\nDo you want to make prediction? (yes/no): ").lower()
    if ch in ["yes", "y"]:
        predict_from_user()
    elif ch in ["no", "n"]:
        print("Program finished.")
        break
    else:
        print("Please enter yes or no.")