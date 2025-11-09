import pandas as pd
import numpy as np
import pickle
from sklearn.pipeline import Pipeline # Required to load the Pipeline object correctly

# --- Data File Names ---
EVAP_DATA_FILE = 'evap_data.csv'
CRYS_DATA_FILE = 'crys_data.csv'

# --- Model File Names ---
EVAP_MODEL_FILE = 'evap_dt_model.pkl'
CRYS_MODEL_FILE = 'crys_dt_model.pkl'

def load_data_and_evaluate(data_file, model_file, input_cols, output_cols, model_name):
    """Loads data and a model, then calculates the R^2 score."""
    print(f"\n--- Evaluating {model_name} Model ---")
    
    try:
        # 1. Load Data
        df = pd.read_csv(data_file)
        X = np.array(df[input_cols].values.copy())
        Y = np.array(df[output_cols].values.copy())

        # 2. Load Model
        with open(model_file, 'rb') as file:
            model = pickle.load(file)
            
        # 3. Calculate R^2 Score
        # The .score() method returns the R^2 coefficient of determination.
        # This metric tells us how well the model simulates the actual output.
        r2_score = model.score(X, Y)
        
        print(f"✅ R^2 Score (Simulation Fit) for {model_name}: **{r2_score:.4f}**")
        print("Interpretation: A score near 1.0 means the model accurately reproduces the historical plant output.")

    except FileNotFoundError:
        print(f"❌ ERROR: One of the files ({data_file} or {model_file}) was not found.")
    except Exception as e:
        print(f"❌ ERROR during evaluation: {e}")


# ==========================================================
#                   EVAPORATOR EVALUATION
# ==========================================================
load_data_and_evaluate(
    data_file=EVAP_DATA_FILE,
    model_file=EVAP_MODEL_FILE,
    input_cols=['steam_pressure_bar', 'juice_flow_tph'],
    output_cols=['actual_steam_use_tph', 'actual_syrup_brix_pct'],
    model_name="Evaporator"
)

# ==========================================================
#                  CRYSTALLIZER EVALUATION
# ==========================================================
load_data_and_evaluate(
    data_file=CRYS_DATA_FILE,
    model_file=CRYS_MODEL_FILE,
    input_cols=['boiling_time_min', 'pan_temp_celsius'],
    output_cols=['actual_molasses_purity_pct'],
    model_name="Crystallizer"
)