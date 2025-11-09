import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LinearRegression 
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline 

# --- MODEL DEFINITION: STABLE SCIKIT-LEARN PIPELINE ---
# We will use the LinearRegression model wrapped in a StandardScaler pipeline,
# which mimics the structure AutoEmulate was trying to create.
def create_model_pipeline():
    """Manually creates a stable scikit-learn Pipeline."""
    return Pipeline([
        ('preprocessor', StandardScaler()),
        ('estimator', LinearRegression())
    ])

# --- 1. EVAPORATOR DIGITAL TWIN MODEL ---
print("Building Evaporator DT Model with Scikit-learn...")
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
    evap_dt_model.fit(X_evap, Y_evap)
    print("✅ Evaporator Model Successfully Fitted.")
    
except Exception as e:
    print(f"❌ CRITICAL ERROR: Manual fitting failed. Error: {e}")
    exit()

# Save the trained model
with open('evap_dt_model.pkl', 'wb') as file:
    pickle.dump(evap_dt_model, file) 
print("💾 Evaporator DT model saved as evap_dt_model.pkl")

# --- 2. CRYSTALLIZER DIGITAL TWIN MODEL ---
print("\nBuilding Crystallizer DT Model with Scikit-learn...")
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