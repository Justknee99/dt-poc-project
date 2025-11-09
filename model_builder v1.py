import pandas as pd
import numpy as np
import pickle
from autoemulate import AutoEmulate 
from sklearn.linear_model import LinearRegression 
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline 

# --- 1. EVAPORATOR MODEL ---
print("Training Evaporator Model...")
try:
    df_evap = pd.read_csv('evap_data.csv')
except FileNotFoundError:
    print("ERROR: evap_data.csv not found. Please check file name and location.")
    exit()

# Define Inputs (X) and Outputs (Y)
X_evap = np.array(df_evap[['steam_pressure_bar', 'juice_flow_tph']].values.copy())
Y_evap = np.array(df_evap[['actual_steam_use_tph', 'actual_syrup_brix_pct']].values.copy())

# Initialize, Setup, and Compare Models
# CRITICAL FIX: Pass data only as positional arguments (X, Y) and rely on default models
ae_evap = AutoEmulate(X_evap, Y_evap) # No model list is passed
ae_evap.compare()

# Select, Refit, and Save the best model
best_emulator_evap = ae_evap.get_best_emulator()
ae_evap.refit(best_emulator_evap) 

# Save the trained model
with open('evap_dt_model.pkl', 'wb') as file:
    pickle.dump(best_emulator_evap.estimator, file) 
print("Evaporator model saved as evap_dt_model.pkl")

# --- 2. CRYSTALLIZER MODEL ---
print("Training Crystallizer Model...")
try:
    df_crys = pd.read_csv('crys_data.csv')
except FileNotFoundError:
    print("ERROR: crys_data.csv not found. Please check file name and location.")
    exit()

# Define Inputs (X) and Outputs (Y)
X_crys = np.array(df_crys[['boiling_time_min', 'pan_temp_celsius']].values.copy())
Y_crys = np.array(df_crys[['actual_molasses_purity_pct']].values.copy())

# Initialize, Setup, and Compare Models
# CRITICAL FIX: Pass data only as positional arguments (X, Y) and rely on default models
ae_crys = AutoEmulate(X_crys, Y_crys) # No model list is passed
ae_crys.compare()

# Select, Refit, and Save the best model
best_emulator_crys = ae_crys.get_best_emulator()
ae_crys.refit(best_emulator_crys)

# Save the trained model
with open('crys_dt_model.pkl', 'wb') as file:
    pickle.dump(best_emulator_crys.estimator, file) 
print("Crystallizer model saved as crys_dt_model.pkl")