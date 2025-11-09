import pandas as pd
import numpy as np
import pickle
# --- NEW IMPORT ---
from sklearn.ensemble import RandomForestRegressor 
# ------------------
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline 
from sklearn.linear_model import LinearRegression # Still imported, but not used in the pipeline

# --- MODEL DEFINITION: USING RANDOM FOREST REGRESSOR ---
def create_model_pipeline():
    """
    Manually creates a stable scikit-learn Pipeline using RandomForestRegressor
    for improved non-linear modeling capability.
    """
    return Pipeline([
        ('preprocessor', StandardScaler()),
        # --- MODEL CHANGED HERE ---
        ('estimator', RandomForestRegressor(n_estimators=100, random_state=42)) 
        # n_estimators=100 is a good starting default for the number of trees.
    ])

# --- 1. EVAPORATOR DIGITAL TWIN MODEL (Will be built with RF now) ---
print("Building Evaporator DT Model with RandomForest...")
try:
    df_evap = pd.read_csv('evap_data.csv')
except FileNotFoundError:
    print("ERROR: evap_data.csv not found. Please check file name and location.")
    exit()

# Define Inputs (X) and Outputs (Y)
X_evap = np.array(df_evap[['steam_pressure_bar', 'juice_flow_tph']].values.copy())
Y_evap = np.array(df_evap[['actual_steam_use_tph', 'actual_syrup_brix_pct']].values.copy())

# 1. Create the model object
evap_dt_model = create_model_pipeline()

# 2. Train (fit) the model directly
try:
    # Note: RandomForest takes longer to fit than LinearRegression
    evap_dt_model.fit(X_evap, Y_evap)
    print("✅ Evaporator Model Successfully Fitted.")
    
except Exception as e:
    print(f"❌ CRITICAL ERROR: Manual fitting failed. Error: {e}")
    exit()

# Save the trained model
with open('evap_dt_model.pkl', 'wb') as file:
    pickle.dump(evap_dt_model, file) 
print("💾 Evaporator DT model saved as evap_dt_model.pkl")

# --- 2. CRYSTALLIZER DIGITAL TWIN MODEL (Will be built with RF now) ---
print("\nBuilding Crystallizer DT Model with RandomForest...")
try:
    df_crys = pd.read_csv('crys_data.csv')
except FileNotFoundError:
    print("ERROR: crys_data.csv not found. Please check file name and location.")
    exit()

# Define Inputs (X) and Outputs (Y)
X_crys = np.array(df_crys[['boiling_time_min', 'pan_temp_celsius']].values.copy())
Y_crys = np.array(df_crys[['actual_molasses_purity_pct']].values.copy())

# 1. Create the model object
crys_dt_model = create_model_pipeline()

# 2. Train (fit) the model directly
try:
    crys_dt_model.fit(X_crys, Y_crys)
    print("✅ Crystallizer Model Successfully Fitted.")
    
except Exception as e:
    print(f"❌ CRITICAL ERROR: Manual fitting failed. Error: {e}")
    exit()

# Save the trained model
with open('crys_dt_model.pkl', 'wb') as file:
    pickle.dump(crys_dt_model, file) 
print("💾 Crystallizer DT model saved as crys_dt_model.pkl")