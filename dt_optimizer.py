import numpy as np
import pickle
from sklearn.pipeline import Pipeline # Required to load the Pipeline object correctly

# --- File Names ---
EVAP_MODEL_FILE = 'evap_dt_model.pkl'
CRYS_MODEL_FILE = 'crys_dt_model.pkl'

# --- 1. Evaporator Optimization Function ---
def optimize_evaporator(model_file=EVAP_MODEL_FILE):
    """
    Performs trade-off optimization for the Evaporator model to find the 
    best balance between maximizing Syrup Brix and minimizing Steam Use.
    Returns: Dict containing optimal inputs and predicted outputs.
    """
    try:
        # Load the model
        with open(model_file, 'rb') as file:
            evap_dt_model = pickle.load(file)
    except FileNotFoundError:
        return {"error": f"Model file not found: {model_file}"}

    # Define the Search Space (Inputs: Pressure, Flow)
    pressure_range = np.linspace(3.0, 5.0, 50)
    flow_range = np.linspace(40.0, 70.0, 50)
    
    P_grid, F_grid = np.meshgrid(pressure_range, flow_range)
    X_search = np.vstack([P_grid.ravel(), F_grid.ravel()]).T

    # Predict Outputs: [steam_use_tph, syrup_brix_pct]
    Y_pred = evap_dt_model.predict(X_search) 
    steam_use_pred = Y_pred[:, 0]
    brix_pred = Y_pred[:, 1]

    # Define the Combined Trade-off Score (Normalized)
    normalized_steam = (steam_use_pred.max() - steam_use_pred) / (steam_use_pred.max() - steam_use_pred.min())
    normalized_brix = (brix_pred - brix_pred.min()) / (brix_pred.max() - brix_pred.min())
    trade_off_score = normalized_steam + normalized_brix

    # Identify the Optimum
    best_index = np.argmax(trade_off_score)

    return {
        "pressure_bar": round(X_search[best_index, 0], 2),
        "flow_tph": round(X_search[best_index, 1], 2),
        "predicted_brix_pct": round(brix_pred[best_index], 3),
        "predicted_steam_use_tph": round(steam_use_pred[best_index], 3),
    }

# --- 2. Crystallizer Optimization Function ---
def optimize_crystallizer(model_file=CRYS_MODEL_FILE):
    """
    Performs optimization for the Crystallizer model to find the 
    settings that result in MINIMUM Molasses Purity.
    Returns: Dict containing optimal inputs and predicted output.
    """
    try:
        # Load the model
        with open(model_file, 'rb') as file:
            crys_dt_model = pickle.load(file)
    except FileNotFoundError:
        return {"error": f"Model file not found: {model_file}"}

    # Define the Search Space (Inputs: Time, Temperature)
    time_range = np.linspace(80.0, 140.0, 50)
    temp_range = np.linspace(70.0, 80.0, 50)

    T_grid, Temp_grid = np.meshgrid(time_range, temp_range)
    X_search = np.vstack([T_grid.ravel(), Temp_grid.ravel()]).T

    # Predict Output: [actual_molasses_purity_pct]
    Y_pred = crys_dt_model.predict(X_search) 
    purity_pred = Y_pred[:, 0]

    # Identify the Optimum (MINIMUM Purity)
    best_index = np.argmin(purity_pred)

    return {
        "boiling_time_min": round(X_search[best_index, 0], 2),
        "pan_temp_celsius": round(X_search[best_index, 1], 2),
        "predicted_molasses_purity_pct": round(purity_pred[best_index], 3),
    }

# --- Example Usage (Only runs when script is executed directly) ---
if __name__ == "__main__":
    print("--- Running Consolidated Digital Twin Optimizer ---")
    
    # Run Evaporator Optimization
    evap_result = optimize_evaporator()
    print("\n✅ Evaporator Optimal Settings:")
    print(evap_result)

    # Run Crystallizer Optimization
    crys_result = optimize_crystallizer()
    print("\n✅ Crystallizer Optimal Settings:")
    print(crys_result)

    print("\nThis script can now be imported and its functions called by other applications.")