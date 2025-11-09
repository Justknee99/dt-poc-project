import pandas as pd
import numpy as np
import pickle
from sklearn.pipeline import Pipeline 

# --- File Name ---
EVAP_MODEL_FILE = 'evap_dt_model.pkl'

# --- 1. Load the Trained Model ---
try:
    with open(EVAP_MODEL_FILE, 'rb') as file:
        evap_dt_model = pickle.load(file)
    print(f"✅ Model loaded: {EVAP_MODEL_FILE}")
except FileNotFoundError:
    print(f"❌ ERROR: {EVAP_MODEL_FILE} not found. Ensure you ran model_builder.py.")
    exit()

# --- 2. Define the Search Space (Grid) ---
# We define reasonable operating ranges for the inputs:
# Steam Pressure: 3.0 to 5.0 bar
# Juice Flow: 40.0 to 70.0 tph
# We use np.linspace to create 50 points across each range (50*50 = 2500 scenarios)
pressure_range = np.linspace(3.0, 5.0, 50)
flow_range = np.linspace(40.0, 70.0, 50)

# Create a 2D grid of all combinations
P_grid, F_grid = np.meshgrid(pressure_range, flow_range)
# Flatten and stack them into a single array for prediction
X_search = np.vstack([P_grid.ravel(), F_grid.ravel()]).T

print(f"Testing {len(X_search)} different operating scenarios...")

# --- 3. Predict Outputs for the Entire Grid ---
# Outputs: [steam_use_tph, syrup_brix_pct]
Y_pred = evap_dt_model.predict(X_search) 
steam_use_pred = Y_pred[:, 0]
brix_pred = Y_pred[:, 1]

# --- 4. Define the Combined Trade-off Score ---
# We need a score that rewards high brix and penalizes high steam use.
# Since the units are different, we first normalize the brix and steam use 
# predictions to a 0-1 range to weigh them equally.

max_steam = steam_use_pred.max()
min_steam = steam_use_pred.min()
max_brix = brix_pred.max()
min_brix = brix_pred.min()

# Normalized metrics (0 to 1 scale)
normalized_steam = (max_steam - steam_use_pred) / (max_steam - min_steam) # Low steam -> High score
normalized_brix = (brix_pred - min_brix) / (max_brix - min_brix)           # High brix -> High score

# Combined Score: We simply add the normalized scores. 
# You could apply weights here (e.g., score = 0.7*brix + 0.3*steam) if cost was more important than quality.
trade_off_score = normalized_steam + normalized_brix

# --- 5. Identify the Optimum Operating Point ---
best_index = np.argmax(trade_off_score)

# Get the optimal inputs
optimal_pressure = X_search[best_index, 0]
optimal_flow = X_search[best_index, 1]

# Get the predicted outputs at the optimum
optimal_steam = steam_use_pred[best_index]
optimal_brix = brix_pred[best_index]

print("\n=======================================================")
print("             🎯 OPTIMAL EVAPORATOR OPERATION")
print("=======================================================")
print(f"**Optimal Input Settings (Trade-off):**")
print(f"   Steam Pressure: {optimal_pressure:.2f} bar")
print(f"   Juice Flow:     {optimal_flow:.2f} tph")
print("-" * 55)
print(f"**Predicted Performance at Optimum:**")
print(f"   Predicted Syrup Brix: {optimal_brix:.3f} % (Quality Maximized)")
print(f"   Predicted Steam Use:  {optimal_steam:.3f} tph (Cost Minimized)")
print("=======================================================")