import pandas as pd
import numpy as np
import pickle
from sklearn.pipeline import Pipeline 

# --- File Name ---
CRYS_MODEL_FILE = 'crys_dt_model.pkl'

# --- 1. Load the Trained Model ---
try:
    with open(CRYS_MODEL_FILE, 'rb') as file:
        crys_dt_model = pickle.load(file)
    print(f"✅ Model loaded: {CRYS_MODEL_FILE}")
except FileNotFoundError:
    print(f"❌ ERROR: {CRYS_MODEL_FILE} not found. Ensure you ran model_builder.py.")
    exit()

# --- 2. Define the Search Space (Grid) ---
# We define reasonable operating ranges for the inputs:
# Boiling Time: 80 to 140 minutes
# Pan Temperature: 70 to 80 Celsius
# We use np.linspace to create 50 points across each range (50*50 = 2500 scenarios)
time_range = np.linspace(80.0, 140.0, 50)
temp_range = np.linspace(70.0, 80.0, 50)

# Create a 2D grid of all combinations
T_grid, Temp_grid = np.meshgrid(time_range, temp_range)
# Flatten and stack them into a single array for prediction
X_search = np.vstack([T_grid.ravel(), Temp_grid.ravel()]).T

print(f"Testing {len(X_search)} different operating scenarios...")

# --- 3. Predict Output for the Entire Grid ---
# Output: [actual_molasses_purity_pct]
Y_pred = crys_dt_model.predict(X_search) 
purity_pred = Y_pred[:, 0]

# --- 4. Identify the Optimum Operating Point (MINIMUM Purity) ---
# The optimization goal is to MINIMIZE molasses purity.
best_index = np.argmin(purity_pred)

# Get the optimal inputs
optimal_time = X_search[best_index, 0]
optimal_temp = X_search[best_index, 1]

# Get the predicted output at the optimum
optimal_purity = purity_pred[best_index]

print("\n=======================================================")
print("             🎯 OPTIMAL CRYSTALLIZER OPERATION")
print("=======================================================")
print(f"**Optimal Input Settings (Minimum Purity):**")
print(f"   Boiling Time:   {optimal_time:.2f} min")
print(f"   Pan Temperature: {optimal_temp:.2f} °C")
print("-" * 55)
print(f"**Predicted Performance at Optimum:**")
print(f"   Predicted Molasses Purity: {optimal_purity:.3f} % (Quality Optimized)")
print("=======================================================")