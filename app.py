import streamlit as st
import numpy as np
import pickle
import pandas as pd
# --- 1. NEW IMPORT: Import the optimization functions ---
from dt_optimizer import optimize_evaporator, optimize_crystallizer
# ----------------------------------------------------

# Load the saved DT models (the Brains)
# CRITICAL: This checks for the .pkl files created by model_builder.py
try:
    with open('evap_dt_model.pkl', 'rb') as f:
        evap_model = pickle.load(f)
    with open('crys_dt_model.pkl', 'rb') as f:
        crys_model = pickle.load(f)
except FileNotFoundError:
    st.error("Model files (.pkl) not found. Please run model_builder.py first to create the models.")
    st.stop()

# --- PRE-CALCULATE OPTIMAL VALUES ---
# Run the optimization logic once for the recommended targets
EVAP_OPTIMUM = optimize_evaporator()
CRYS_OPTIMUM = optimize_crystallizer()

# --- Core Prediction Functions ---
# Note: Using fixed SOP baselines based on your high-cost/low-output data
SOP_EVAP_STEAM = 11.0 # Average Steam Use from data
SOP_EVAP_BRIX = 65.0 # Average Brix from data
SOP_CRYS_PURITY = 35.0 # Average Purity from data


def predict_evaporator(pressure, flow):
    """Predicts Steam Use and Syrup Brix using the Evaporator DT model."""
    sim_input = np.array([[pressure, flow]])
    sim_outputs = evap_model.predict(sim_input)[0]
    return sim_outputs

def predict_crystallizer(time, temp):
    """Predicts Molasses Purity using the Crystallizer DT model."""
    sim_input = np.array([[time, temp]])
    # Use [0] to handle the single output for Crystallizer
    sim_output = crys_model.predict(sim_input)[0, 0] 
    return sim_output


# --- STREAMLIT APP LAYOUT ---
st.set_page_config(layout="wide")
st.title("✨ Sugar Refinery Digital Twin POC")
st.markdown("Use the sliders below to run **'What If' simulations** and instantly predict the impact on **Cost** and **Yield**.")

st.divider()

tab1, tab2 = st.tabs(["💰 Energy & Cost Optimization (Evaporator)", "📈 Yield Optimization (Crystallizer)"])

# --- EVAPORATOR TAB ---
with tab1:
    st.header("Evaporator Simulation: Lowering Steam Cost")
    
    # --- NEW: DISPLAY OPTIMAL TARGETS ---
    with st.expander("DT Recommended Optimal Settings (Max Brix, Min Steam)", expanded=True):
        st.write("The Digital Twin has identified these settings as the best trade-off:")
        col_opt1, col_opt2, col_opt3 = st.columns(3)
        col_opt1.metric("Optimal Steam Pressure", f"{EVAP_OPTIMUM['pressure_bar']} bar")
        col_opt2.metric("Optimal Juice Flow", f"{EVAP_OPTIMUM['flow_tph']} t/hr")
        col_opt3.metric("Predicted Brix", f"{EVAP_OPTIMUM['predicted_brix_pct']} %")
    # ---------------------------------
    
    st.markdown("---") # Visual separator
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.subheader("Current Settings & Baselines")
        st.metric(label="Steam Pressure (SOP)", value="2.2 Bar (High Cost)")
        st.metric(label="Juice Flow (SOP)", value="100 t/hr")
        st.metric(label="Baseline Steam Use", value=f"{SOP_EVAP_STEAM} t/hr")
        st.metric(label="Baseline Syrup Brix", value=f"{SOP_EVAP_BRIX}%")

    with col_b:
        st.subheader("Proposed DT Optimized Change (Manual Simulation)")
        # Proposed optimal settings for cost reduction
        new_pressure = st.slider("Steam Pressure (Bar) ⬇️", 1.5, 2.5, 1.8, 0.1, key='p') 
        new_flow = st.slider("Juice Flow (t/hr)", 90, 110, 100, 5, key='f')
        
    if st.button('Run Evaporator SIM', key='run_evap'):
        # Ensure correct data type usage here, sometimes numpy floats cause issues in display
        sim_out = predict_evaporator(new_pressure, new_flow)
        
        results_df = pd.DataFrame({
            'Metric': ['Steam Use (t/hr)', 'Syrup Brix (%)'],
            'Current SOP': [f"{SOP_EVAP_STEAM:.2f}", f"{SOP_EVAP_BRIX:.2f}"],
            'SIM Result': [f"{sim_out[0]:.2f}", f"{sim_out[1]:.2f}"]
        })

        st.markdown("### DT Prediction:")
        st.dataframe(results_df, hide_index=True)
        
        steam_saved = SOP_EVAP_STEAM - sim_out[0]
        brix_change = sim_out[1] - SOP_EVAP_BRIX
        
        st.success(f"**Savings:** Predicted **{steam_saved:.2f} t/hr steam saved!**")
        st.info(f"**Impact:** Predicted Brix change is **{brix_change:.2f}%**. (Must remain stable/acceptable)")


# --- CRYSTALLIZER TAB ---
with tab2:
    st.header("Crystallizer Simulation: Increasing Sugar Yield")
    
    # --- NEW: DISPLAY OPTIMAL TARGETS ---
    with st.expander("DT Recommended Optimal Settings (Min Molasses Purity)", expanded=True):
        st.write("The Digital Twin has identified these settings for maximum sugar recovery:")
        col_opt4, col_opt5, col_opt6 = st.columns(3)
        col_opt4.metric("Optimal Boiling Time", f"{CRYS_OPTIMUM['boiling_time_min']} min")
        col_opt5.metric("Optimal Pan Temperature", f"{CRYS_OPTIMUM['pan_temp_celsius']} °C")
        col_opt6.metric("Predicted Purity", f"{CRYS_OPTIMUM['predicted_molasses_purity_pct']} %")
    # ---------------------------------

    st.markdown("---") # Visual separator
    
    col_c, col_d = st.columns(2)
    
    with col_c:
        st.subheader("Current Settings & Baselines")
        st.metric(label="Boiling Time (SOP)", value="180 min")
        st.metric(label="Pan Temperature (SOP)", value="70 °C")
        st.metric(label="Baseline Purity", value=f"{SOP_CRYS_PURITY:.2f} % (High Loss)")

    with col_d:
        st.subheader("Proposed DT Optimized Change (Manual Simulation)")
        # Proposed optimal settings for yield increase (purity drop)
        new_time = st.slider("Boiling Time (min) ⬆️", 160, 200, 195, 5, key='t')
        new_temp = st.slider("Pan Temperature (°C) ⬇️", 65, 75, 68, 1, key='e')

    if st.button('Run Crystallizer SIM', key='run_crys'):
        sim_purity = predict_crystallizer(new_time, new_temp)

        results_df_crys = pd.DataFrame({
            'Metric': ['Molasses Purity (%)'],
            'Current SOP': [f"{SOP_CRYS_PURITY:.2f}"],
            'SIM Result': [f"{sim_purity:.2f}"]
        })
        
        purity_drop = SOP_CRYS_PURITY - sim_purity
        
        st.markdown("### DT Prediction:")
        st.dataframe(results_df_crys, hide_index=True)
        
        if purity_drop > 0:
            st.success(f"**Yield Increase!** Predicted Purity drop is **{purity_drop:.2f}%**. Lower purity means **more sugar recovered!**")
        else:
            st.warning(f"Purity increased by {abs(purity_drop):.2f}%. This combination reduces yield.")