import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import re

# Set page configuration
st.set_page_config(page_title="Cloud ML Load Balancer", layout="wide")

# Function to clean column names (same as backend)
def clean_column_names(name):
    name = name.replace('|', ' ').replace('#', ' ')
    name = re.sub(' +', ' ', name)
    return name.strip()

# --- HEADER ---
st.title("🌐 ML-Based Cloud Load Balancer Dashboard")
st.markdown("""
This application monitors cloud server metrics and uses a **Random Forest Model** to predict system load for proactive resource allocation.
""")

# --- SIDEBAR: Load Model & Data ---
st.sidebar.header("Configuration")
uploaded_file = st.sidebar.file_uploader("Upload Server Report (CSV)", type="csv")

try:
    with open('cloud_load_balancer_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('model_features.pkl', 'rb') as f:
        model_features = pickle.load(f)
    st.sidebar.success("✅ Model Loaded Successfully")
except FileNotFoundError:
    st.sidebar.error("❌ Model file not found. Please run backend code first.")

# --- MAIN LOGIC ---
if uploaded_file is not None:
    # Read and clean data
    df = pd.read_csv(uploaded_file)
    df.columns = [clean_column_names(col) for col in df.columns]
    st.write("Uploaded CSV columns:", df.columns.tolist())
    
    # Dashboard Tabs
    tab1, tab2, tab3 = st.tabs(["📊 Live Monitoring", "📈 Analytics", "🤖 ML Predictions"])

    with tab1:
        st.subheader("Current System State")
        col1, col2, col3, col4 = st.columns(4)
        
        # Displaying latest metrics as KPI cards
        latest = df.iloc[-1]
        if 'CPU %' in df.columns:
            col1.metric("CPU Usage", f"{latest['CPU %']}%")
        else:
            col1.metric("CPU Usage", "N/A")
        if 'RAM Free MB' in df.columns:
            col2.metric("Free RAM", f"{latest['RAM Free MB']} MB")
        else:
            col2.metric("Free RAM", "N/A")
        if 'Disk Write MB/s' in df.columns:
            col3.metric("Disk Write", f"{latest['Disk Write MB/s']} MB/s")
        else:
            col3.metric("Disk Write", "N/A")
        if 'Temperature CPU Package' in df.columns:
            col4.metric("CPU Temp", f"{latest['Temperature CPU Package']}°C")
        elif 'CPU Package Temp' in df.columns:
            col4.metric("CPU Temp", f"{latest['CPU Package Temp']}°C")
        else:
            col4.metric("CPU Temp", "N/A")

        st.dataframe(df.tail(10), use_container_width=True)

    with tab2:
        st.subheader("Visual Analytics")
        fig_col1, fig_col2 = st.columns(2)

        with fig_col1:
            st.write("**CPU & Memory Usage Over Time**")
            fig, ax = plt.subplots()
            if 'CPU %' in df.columns:
                ax.plot(df.index, df['CPU %'], color='red', label='CPU %')
            if 'Load Memory' in df.columns:
                ax.plot(df.index, df['Load Memory'], color='blue', label='Memory %')
            plt.legend()
            st.pyplot(fig)

        with fig_col2:
            st.write("**Correlation of System Metrics**")
            fig2, ax2 = plt.subplots()
            numeric_df = df.select_dtypes(include=[np.number])
            sns.heatmap(numeric_df.corr(), cmap="YlGnBu", ax=ax2)
            st.pyplot(fig2)

    with tab3:
        st.subheader("Predictive Load Balancing")
        st.write("Using the trained model to predict 'Total CPU Load' based on current telemetry.")
        
        # Check if all required features are present
        missing_features = [f for f in model_features if f not in df.columns]
        if missing_features:
            st.error("The uploaded CSV does not have all the required features for ML predictions. Please upload the full 'HeavyLoad_Report.csv' file that was used for training the model.")
        else:
            # Prepare data for prediction
            # Ensure input data has the same columns used during training
            input_data = df[model_features].tail(5)
            predictions = model.predict(input_data)
            
            results_df = input_data.copy()
            results_df['PREDICTED_LOAD'] = predictions
            
            st.write("### Predicted Future Load")
            st.line_chart(results_df['PREDICTED_LOAD'])
            
            # Logic for Load Balancer Action
            avg_pred = predictions.mean()
            if avg_pred > 80:
                st.error(f"⚠️ HIGH LOAD DETECTED ({avg_pred:.2f}%). Recommended Action: SCALE UP / Spin up new VM.")
            elif avg_pred < 20:
                st.warning(f"📉 LOW LOAD DETECTED ({avg_pred:.2f}%). Recommended Action: SCALE DOWN / Consolidate.")
            else:
                st.success(f"✅ STABLE LOAD ({avg_pred:.2f}%). No action required.")

else:
    st.info("Please upload a CSV file in the sidebar to begin analysis.")

