import pickle
import numpy as np
import pandas as pd

# --- Helper Function for Testing ---
def load_and_predict(model_filename, X_new, model_name):
    """Loads a model from a file and makes a prediction."""
    print(f"\n--- Testing {model_name} Model ---")
    
    try:
        # 1. Load the model from the pickle file
        with open(model_filename, 'rb') as file:
            model = pickle.load(file)
        
        print(f"✅ Successfully loaded model: {model_filename}")
        
        # 2. Make predictions
        # The Pipeline automatically handles the StandardScaler transformation
        y_pred = model.predict(X_new)
        
        print(f"Input features (X_new):\n{X_new}")
        print(f"\nPredicted outputs (y_pred):\n{y_pred}")
        
    except FileNotFoundError:
        print(f"❌ ERROR: {model_filename} not found.")
    except Exception as e:
        print(f"❌ ERROR during prediction: {e}")

# ==========================================================
#                  EVAPORATOR MODEL TEST
# ==========================================================
# Evaporator Inputs: ['steam_pressure_bar', 'juice_flow_tph']
# Expected Outputs: ['actual_steam_use_tph', 'actual_syrup_brix_pct']

# Sample input data for the Evaporator (e.g., higher pressure, lower flow)
X_evap_new = np.array([
    [4.5, 50.0],  # Example 1
    [3.8, 65.0]   # Example 2
])

load_and_predict('evap_dt_model.pkl', X_evap_new, "Evaporator")


# ==========================================================
#                 CRYSTALLIZER MODEL TEST
# ==========================================================
# Crystallizer Inputs: ['boiling_time_min', 'pan_temp_celsius']
# Expected Output: ['actual_molasses_purity_pct']

# Sample input data for the Crystallizer
X_crys_new = np.array([
    [120.0, 75.0], # Example 1
    [95.0, 72.5]  # Example 2
])

load_and_predict('crys_dt_model.pkl', X_crys_new, "Crystallizer")