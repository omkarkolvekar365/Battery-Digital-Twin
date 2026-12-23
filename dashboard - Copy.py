import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from tensorflow.keras.models import load_model
from sequence_generator_v2 import create_sequences

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Battery Digital Twin",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# STYLE
# ==========================================================

st.markdown("""

<style>

.main{
    background-color:#0E1117;
}

.metric-card{

    background:#1E1E1E;

    padding:18px;

    border-radius:15px;

    text-align:center;

    box-shadow:0px 0px 15px rgba(0,255,255,0.25);

}

.title{

    font-size:42px;

    font-weight:bold;

    color:#00E5FF;

}

.subtitle{

    color:#BBBBBB;

    font-size:18px;

}

</style>

""", unsafe_allow_html=True)

# ==========================================================
# HEADER
# ==========================================================

st.markdown("""

<div class='title'>
🔋 Battery Digital Twin
</div>

<div class='subtitle'>
Battery Monitoring 
</div>

""", unsafe_allow_html=True)

st.write("")
st.write("")

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.header("Dashboard Settings")

battery_name = st.sidebar.selectbox(

    "Battery",

    [

        "B0005",
        "B0006",
        "B0007",
        "B0018"

    ]

)

model_choice = st.sidebar.selectbox(

    "Model",

    [

        "Proposed",
        "CNN_LSTM",
        "LSTM",
        "GRU"

    ]

)

refresh = st.sidebar.checkbox("Auto Refresh", False)

if refresh:

    time.sleep(2)

    st.rerun()

# ==========================================================
# LOAD DATASET
# ==========================================================

@st.cache_data
def load_dataset():

    return pd.read_csv("battery_dataset.csv")

df = load_dataset()

battery_df = df[
    df["battery"] == battery_name
].reset_index(drop=True)

# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource
def load_selected_model(name):

    return load_model(
        f"results/{name}.keras"
    )

model = load_selected_model(model_choice)

# ==========================================================
# LOAD SCALER
# ==========================================================

target_scaler = joblib.load(
    "results/target_scaler.pkl"
)
# ==========================================================
# FEATURE COLUMNS
# ==========================================================

feature_columns = [

    "voltage",
    "current",
    "temperature",
    "SOC",
    "Power",
    "Energy",
    "dV_dt",
    "dI_dt",
    "dT_dt",
    "Resistance",
    "Voltage_MA",
    "Current_MA"

]

# ==========================================================
# CREATE SEQUENCES
# ==========================================================

X_seq, y_seq = create_sequences(

    battery_df,

    window=60

)

# ==========================================================
# MODEL PREDICTION
# ==========================================================

prediction = model.predict(

    X_seq,

    verbose=0

)

prediction = np.column_stack([

    prediction[0].flatten(),
    prediction[1].flatten(),
    prediction[2].flatten()

])

# ==========================================================
# CONVERT BACK TO ORIGINAL UNITS
# ==========================================================

prediction = target_scaler.inverse_transform(
    prediction
)

true = y_seq

# ==========================================================
# LATEST PREDICTION
# ==========================================================

soc = float(prediction[-1,0])

soh = float(prediction[-1,1])

rul = float(prediction[-1,2])

# ==========================================================
# BATTERY STATUS
# ==========================================================

if soh >= 0.90:

    health = "🟢 Excellent"

elif soh >= 0.80:

    health = "🟢 Good"

elif soh >= 0.70:

    health = "🟡 Moderate"

elif soh >= 0.60:

    health = "🟠 Poor"

else:

    health = "🔴 Replace Soon"

# ==========================================================
# TOP METRICS
# ==========================================================

c1, c2, c3, c4 = st.columns(4)

c1.metric(

    "SOC",

    f"{soc:.2%}"

)

c2.metric(

    "SOH",

    f"{soh:.2%}"

)

c3.metric(

    "Remaining Useful Life",

    f"{rul:.0f} cycles"

)

c4.metric(

    "Battery Health",

    health

)

st.divider()
# ==========================================================
# GAUGE CHART FUNCTION
# ==========================================================

def gauge(title, value, minimum, maximum, suffix=""):

    fig = go.Figure(

        go.Indicator(

            mode="gauge+number",

            value=float(value),

            number={

                "suffix": suffix,

                "font": {"size": 34}

            },

            title={

                "text": title,

                "font": {"size": 22}

            },

            gauge={

                "axis": {

                    "range": [minimum, maximum]

                },

                "bar": {

                    "thickness": 0.35

                },

                "steps": [

                    {

                        "range": [minimum, minimum + (maximum-minimum)*0.5],

                        "color": "#FF4B4B"

                    },

                    {

                        "range": [minimum + (maximum-minimum)*0.5,
                                  minimum + (maximum-minimum)*0.75],

                        "color": "#F6C85F"

                    },

                    {

                        "range": [minimum + (maximum-minimum)*0.75,
                                  maximum],

                        "color": "#00CC96"

                    }

                ]

            }

        )

    )

    fig.update_layout(

        height=320,

        margin=dict(l=20, r=20, t=50, b=20)

    )

    return fig


# ==========================================================
# DISPLAY GAUGES
# ==========================================================

g1, g2, g3 = st.columns(3)

with g1:

    st.plotly_chart(

        gauge(

            "State of Charge",

            soc * 100,

            0,

            100,

            "%"

        ),

        use_container_width=True,

        key="soc_gauge"

    )

with g2:

    st.plotly_chart(

        gauge(

            "State of Health",

            soh * 100,

            0,

            100,

            "%"

        ),

        use_container_width=True,

        key="soh_gauge"

    )

with g3:

    max_rul = max(

        float(np.max(true[:,2])),

        float(rul)

    )

    st.plotly_chart(

        gauge(

            "Remaining Useful Life",

            rul,

            0,

            max_rul,

            ""

        ),

        use_container_width=True,

        key="rul_gauge"

    )

st.divider()
# ==========================================================
# PREDICTION vs GROUND TRUTH
# ==========================================================

st.subheader("Prediction vs Ground Truth")

tab1, tab2, tab3 = st.tabs([

    "SOC",

    "SOH",

    "RUL"

])

# ==========================================================
# SOC
# ==========================================================

with tab1:

    fig_soc = go.Figure()

    fig_soc.add_trace(

        go.Scatter(

            y=true[:,0],

            mode="lines",

            name="Ground Truth",

            line=dict(width=2)

        )

    )

    fig_soc.add_trace(

        go.Scatter(

            y=prediction[:,0],

            mode="lines",

            name="Prediction",

            line=dict(width=2)

        )

    )

    fig_soc.update_layout(

        title="State of Charge",

        xaxis_title="Sample",

        yaxis_title="SOC",

        height=450

    )

    st.plotly_chart(

        fig_soc,

        use_container_width=True,

        key="soc_prediction_plot"

    )

# ==========================================================
# SOH
# ==========================================================

with tab2:

    fig_soh = go.Figure()

    fig_soh.add_trace(

        go.Scatter(

            y=true[:,1],

            mode="lines",

            name="Ground Truth",

            line=dict(width=2)

        )

    )

    fig_soh.add_trace(

        go.Scatter(

            y=prediction[:,1],

            mode="lines",

            name="Prediction",

            line=dict(width=2)

        )

    )

    fig_soh.update_layout(

        title="State of Health",

        xaxis_title="Sample",

        yaxis_title="SOH",

        height=450

    )

    st.plotly_chart(

        fig_soh,

        use_container_width=True,

        key="soh_prediction_plot"

    )

# ==========================================================
# RUL
# ==========================================================

with tab3:

    fig_rul = go.Figure()

    fig_rul.add_trace(

        go.Scatter(

            y=true[:,2],

            mode="lines",

            name="Ground Truth",

            line=dict(width=2)

        )

    )

    fig_rul.add_trace(

        go.Scatter(

            y=prediction[:,2],

            mode="lines",

            name="Prediction",

            line=dict(width=2)

        )

    )

    fig_rul.update_layout(

        title="Remaining Useful Life",

        xaxis_title="Sample",

        yaxis_title="Cycles",

        height=450

    )

    st.plotly_chart(

        fig_rul,

        use_container_width=True,

        key="rul_prediction_plot"

    )

st.divider()
# ==========================================================
# BATTERY SIGNALS
# ==========================================================

st.subheader("Battery Signals")

signal_tabs = st.tabs([

    "Voltage",
    "Current",
    "Temperature",
    "Power",
    "Energy",
    "Resistance"

])

# ==========================================================
# Voltage
# ==========================================================

with signal_tabs[0]:

    fig = px.line(

        battery_df,

        y="voltage",

        title="Voltage"

    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="voltage_plot"
    )

# ==========================================================
# Current
# ==========================================================

with signal_tabs[1]:

    fig = px.line(

        battery_df,

        y="current",

        title="Current"

    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="current_plot"
    )

# ==========================================================
# Temperature
# ==========================================================

with signal_tabs[2]:

    fig = px.line(

        battery_df,

        y="temperature",

        title="Temperature"

    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="temperature_plot"
    )

# ==========================================================
# Power
# ==========================================================

with signal_tabs[3]:

    fig = px.line(

        battery_df,

        y="Power",

        title="Power"

    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="power_plot"
    )

# ==========================================================
# Energy
# ==========================================================

with signal_tabs[4]:

    fig = px.line(

        battery_df,

        y="Energy",

        title="Energy"

    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="energy_plot"
    )

# ==========================================================
# Resistance
# ==========================================================

with signal_tabs[5]:

    fig = px.line(

        battery_df,

        y="Resistance",

        title="Internal Resistance"

    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="resistance_plot"
    )

# ==========================================================
# DOWNLOAD PREDICTIONS
# ==========================================================

st.divider()

st.subheader("Download Predictions")

prediction_df = pd.DataFrame({

    "True_SOC": true[:,0],
    "Predicted_SOC": prediction[:,0],

    "True_SOH": true[:,1],
    "Predicted_SOH": prediction[:,1],

    "True_RUL": true[:,2],
    "Predicted_RUL": prediction[:,2]

})

csv = prediction_df.to_csv(index=False).encode("utf-8")

st.download_button(

    label="📥 Download Prediction Results",

    data=csv,

    file_name=f"{battery_name}_{model_choice}_predictions.csv",

    mime="text/csv"

)

# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown(
    """
    <center>

    <h4>🔋 Battery Digital Twin</h4>

    <p>
    AI Dashboard for SOC, SOH and RUL Prediction
    </p>

    </center>
    """,
    unsafe_allow_html=True
)