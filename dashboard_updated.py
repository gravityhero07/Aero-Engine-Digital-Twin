import os
import time
import subprocess

import joblib
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from fault_diagnosis import diagnose_fault


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Aero Engine Digital Twin",
    page_icon="✈️",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

REQUEST_PATH = os.path.join(
    BASE_DIR,
    "dashboard_request.csv"
)

LIVE_INPUT_PATH = os.path.join(
    BASE_DIR,
    "Live_ML_Input.csv"
)

PREDICTION_PATH = os.path.join(
    BASE_DIR,
    "Live_ML_Prediction.csv"
)

LIVE_SIM_PATH = os.path.join(
    BASE_DIR,
    "Live_Simulation_Data.csv"
)

CLASSIFIER_PATH = os.path.join(
    BASE_DIR,
    "engine_state_classifier_combined.pkl"
)

RUL_MODEL_PATH = os.path.join(
    BASE_DIR,
    "rul_regressor.pkl"
)

FEATURES_PATH = os.path.join(
    BASE_DIR,
    "model_features.pkl"
)

FAULT_THRESHOLD = 0.30


# ============================================================
# CRITICAL SAFETY LIMITS
# ============================================================

CRITICAL_EGT_C = 850.0
CRITICAL_VIBRATION_MM_S = 8.0


# ============================================================
# STYLE
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background:
            linear-gradient(
                160deg,
                #050912,
                #08131e 55%,
                #071019
            );
        color:#eaf4fb;
    }

    .block-container {
        max-width:1450px;
        padding-top:1.5rem;
    }

    div[data-testid="stMetric"] {
        background:rgba(15,26,42,.72);
        border:1px solid rgba(0,217,255,.20);
        border-radius:14px;
        padding:16px;
    }

    .stButton > button {
        width:100%;
        height:3.2rem;
        font-size:18px;
        font-weight:700;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD ML MODELS ONCE
# ============================================================

@st.cache_resource(
    show_spinner="Loading AI models..."
)
def load_models():

    classifier = joblib.load(
        CLASSIFIER_PATH
    )

    rul_model = joblib.load(
        RUL_MODEL_PATH
    )

    model_features = joblib.load(
        FEATURES_PATH
    )

    return (
        classifier,
        rul_model,
        model_features
    )


# ============================================================
# DATA LOADERS
# ============================================================

def load_prediction():

    if not os.path.exists(
        PREDICTION_PATH
    ):
        return None

    try:

        return pd.read_csv(
            PREDICTION_PATH
        )

    except Exception:

        return None


def load_simulation_data():

    if not os.path.exists(
        LIVE_SIM_PATH
    ):
        return None

    try:

        return pd.read_csv(
            LIVE_SIM_PATH
        )

    except Exception:

        return None


# ============================================================
# GRAPH FUNCTION
# ============================================================

def trend(
    data,
    y,
    title,
    unit
):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=data["Time"],
            y=data[y],
            mode="lines",
            name=title
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title=unit,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            color="#9fb4c7"
        ),
        height=300
    )

    return fig


# ============================================================
# RUN MATLAB / SIMULINK
# ============================================================

def run_simulink(
    throttle,
    altitude,
    ambient,
    airspeed
):

    request = pd.DataFrame(
        [
            {
                "Throttle_pct": throttle,
                "Altitude_m": altitude,
                "Ambient_C": ambient,
                "Airspeed_kmh": airspeed
            }
        ]
    )

    request.to_csv(
        REQUEST_PATH,
        index=False
    )

    safe_dir = BASE_DIR.replace(
        "'",
        "''"
    )

    matlab_command = (
        f"cd('{safe_dir}'); "
        "run_digital_twin_from_dashboard"
    )

    start = time.perf_counter()

    try:

        result = subprocess.run(
            [
                "matlab",
                "-batch",
                matlab_command
            ],
            cwd=BASE_DIR,
            capture_output=True,
            text=True
        )

    except FileNotFoundError:

        return (
            False,
            0,
            "MATLAB command not found."
        )

    elapsed = (
        time.perf_counter()
        -
        start
    )

    if result.returncode != 0:

        return (
            False,
            elapsed,
            result.stdout
            +
            "\n"
            +
            result.stderr
        )

    return (
        True,
        elapsed,
        result.stdout
    )


# ============================================================
# AI PREDICTION
# ============================================================

def run_ai_prediction():

    if not os.path.exists(
        LIVE_INPUT_PATH
    ):

        raise FileNotFoundError(
            "Live_ML_Input.csv not found."
        )

    classifier, rul_model, model_features = (
        load_models()
    )

    input_df = pd.read_csv(
        LIVE_INPUT_PATH
    )

    if input_df.empty:

        raise ValueError(
            "Live_ML_Input.csv is empty."
        )

    model_features = list(
        model_features
    )

    X = input_df[
        model_features
    ].copy()

    start = time.perf_counter()

    classes = list(
        classifier.classes_
    )

    fault_index = classes.index(
        "Fault/Degraded"
    )

    probabilities = (
        classifier.predict_proba(X)
    )

    fault_probability = float(
        probabilities[0][fault_index]
    )

    if (
        fault_probability
        >=
        FAULT_THRESHOLD
    ):

        condition = (
            "Fault/Degraded"
        )

    else:

        condition = (
            "Normal"
        )

    remaining_time = float(
        rul_model.predict(X)[0]
    )

    remaining_time = max(
        remaining_time,
        0.0
    )

    if condition == "Fault/Degraded":

        if remaining_time <= 60:

            recommendation = (
                "Maintenance Required"
            )

        else:

            recommendation = (
                "Inspect Engine"
            )

    else:

        recommendation = (
            "Engine Healthy"
        )

    prediction_time = (
        time.perf_counter()
        -
        start
    )

    result = input_df.copy()

    result[
        "Engine_Condition"
    ] = condition

    result[
        "Fault_Probability_pct"
    ] = (
        fault_probability
        *
        100
    )

    result[
        "Remaining_Useful_Time_min"
    ] = remaining_time

    result[
        "Recommendation"
    ] = recommendation

    result.to_csv(
        PREDICTION_PATH,
        index=False
    )

    return (
        result,
        prediction_time
    )


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "✈️ Aero Engine Digital Twin"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Sensor Data",
        "About"
    ]
)

st.sidebar.success(
    "🟢 Digital Twin Online"
)


# ============================================================
# DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    st.title(
        "✈️ AERO ENGINE DIGITAL TWIN"
    )

    st.caption(
        "Operating Inputs → "
        "Simulink Digital Twin → "
        "AI Health Monitoring → "
        "Safety Override → "
        "Fault Diagnosis → "
        "Remaining Useful Time"
    )


    # ========================================================
    # OPERATING INPUTS
    # ========================================================

    st.subheader(
        "Digital Twin Operating Inputs"
    )

    i1, i2, i3, i4 = st.columns(4)


    with i1:

        input_throttle = st.number_input(
            "Throttle (%)",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=1.0
        )


    with i2:

        input_altitude = st.number_input(
            "Altitude (m)",
            min_value=0.0,
            max_value=20000.0,
            value=3000.0,
            step=100.0
        )


    with i3:

        input_ambient = st.number_input(
            "Ambient Temperature (°C)",
            min_value=-50.0,
            max_value=60.0,
            value=20.0,
            step=1.0
        )


    with i4:

        input_airspeed = st.number_input(
            "Airspeed (km/h)",
            min_value=0.0,
            max_value=300.0,
            value=100.0,
            step=5.0
        )


    # ========================================================
    # RUN BUTTON
    # ========================================================

    if st.button(
        "▶ RUN DIGITAL TWIN",
        use_container_width=True
    ):

        total_start = (
            time.perf_counter()
        )

        with st.spinner(
            "Running MATLAB/Simulink Digital Twin..."
        ):

            (
                success,
                simulink_time,
                matlab_message
            ) = run_simulink(
                input_throttle,
                input_altitude,
                input_ambient,
                input_airspeed
            )


        if not success:

            st.error(
                "Simulink run failed."
            )

            with st.expander(
                "Show MATLAB error"
            ):

                st.code(
                    matlab_message
                )

            st.stop()


        try:

            with st.spinner(
                "Running AI engine analysis..."
            ):

                (
                    prediction,
                    ml_time
                ) = run_ai_prediction()


        except Exception as error:

            st.error(
                "AI prediction failed."
            )

            st.exception(
                error
            )

            st.stop()


        total_time = (
            time.perf_counter()
            -
            total_start
        )


        st.session_state[
            "timing"
        ] = {

            "simulink":
                simulink_time,

            "ml":
                ml_time,

            "total":
                total_time
        }


        st.session_state[
            "run_complete"
        ] = True


        st.session_state[
            "ambient"
        ] = input_ambient


        st.rerun()


    # ========================================================
    # RUN COMPLETED
    # ========================================================

    if st.session_state.get(
        "run_complete",
        False
    ):

        st.success(
            "✅ DIGITAL TWIN RUN COMPLETED"
        )


    # ========================================================
    # SYSTEM PERFORMANCE
    # ========================================================

    if "timing" in st.session_state:

        timing = (
            st.session_state[
                "timing"
            ]
        )

        st.subheader(
            "System Performance"
        )

        t1, t2, t3 = st.columns(3)

        t1.metric(
            "MATLAB + Simulink",
            f"{timing['simulink']:.2f} s"
        )

        t2.metric(
            "AI Prediction",
            f"{timing['ml']:.3f} s"
        )

        t3.metric(
            "Total Run Time",
            f"{timing['total']:.2f} s"
        )


    st.divider()


    # ========================================================
    # LOAD RESULTS
    # ========================================================

    prediction_df = (
        load_prediction()
    )

    if prediction_df is None:

        st.info(
            "Enter operating conditions "
            "and press RUN DIGITAL TWIN."
        )

        st.stop()


    latest = (
        prediction_df.iloc[-1]
    )


    sim_df = (
        load_simulation_data()
    )


    # ========================================================
    # ORIGINAL ML RESULTS
    # ========================================================

    state = latest[
        "Engine_Condition"
    ]

    fault_probability = latest[
        "Fault_Probability_pct"
    ]

    remaining_time = latest[
        "Remaining_Useful_Time_min"
    ]

    recommendation = latest[
        "Recommendation"
    ]


    # ========================================================
    # NORMAL FAULT DIAGNOSIS
    # ========================================================

    detected_fault, fault_scores = (
        diagnose_fault(
            latest,
            sim_df
        )
    )


    # ========================================================
    # CRITICAL SAFETY OVERRIDE
    # ========================================================

    egt_value = float(
        latest[
            "EGT_C"
        ]
    )

    vibration_value = float(
        latest[
            "Vibration_mm_s"
        ]
    )

    safety_override = False
    safety_fault = None


    # Critical EGT
    if (
        egt_value
        >=
        CRITICAL_EGT_C
    ):

        safety_override = True

        safety_fault = (
            "Critical Overheating"
        )


    # Critical vibration
    elif (
        vibration_value
        >=
        CRITICAL_VIBRATION_MM_S
    ):

        safety_override = True

        safety_fault = (
            "Critical Abnormal Vibration"
        )


    # Apply safety override
    if safety_override:

        state = (
            "Fault/Degraded"
        )

        detected_fault = (
            safety_fault
        )

        recommendation = (
            "Maintenance Required"
        )


    # ========================================================
    # VIRTUAL ENGINE SENSORS
    # ========================================================

    st.subheader(
        "Virtual Engine Sensors"
    )

    c1, c2, c3, c4, c5 = (
        st.columns(5)
    )


    c1.metric(
        "Engine RPM",
        f"{latest['Engine_RPM']:.1f}"
    )


    c2.metric(
        "EGT",
        f"{egt_value:.1f} °C"
    )


    c3.metric(
        "Fuel Flow",
        f"{latest['Fuel_Flow_Lph']:.2f} L/h"
    )


    c4.metric(
        "Vibration",
        f"{vibration_value:.2f} mm/s"
    )


    c5.metric(
        "Altitude",
        f"{latest['Altitude_m']:.0f} m"
    )


    # ========================================================
    # ENGINE HEALTH
    # ========================================================

    st.subheader(
        "Engine Health & Prognosis"
    )


    a, b, c, d = st.columns(4)


    a.metric(
        "Engine Condition",
        state
    )


    b.metric(
        "Fault Probability",
        f"{fault_probability:.1f}%"
    )


    c.metric(
        "Remaining Useful Time",
        f"{remaining_time:.2f} min"
    )


    d.metric(
        "Detected Fault",
        detected_fault
    )


    # ========================================================
    # SAFETY ALERT
    # ========================================================

    if safety_override:

        st.error(
            f"🔴 CRITICAL SAFETY ALERT: "
            f"{safety_fault}"
        )

        st.warning(
            "Immediate inspection or maintenance "
            "is recommended because a critical "
            "sensor limit has been exceeded."
        )


    # ========================================================
    # NORMAL RECOMMENDATION
    # ========================================================

    elif (
        recommendation
        ==
        "Maintenance Required"
    ):

        st.error(
            "🔴 MAINTENANCE REQUIRED"
        )


    elif (
        recommendation
        ==
        "Inspect Engine"
    ):

        st.warning(
            "🟡 INSPECT ENGINE"
        )


    else:

        st.success(
            "🟢 ENGINE HEALTHY"
        )


    # ========================================================
    # SAFETY LIMIT STATUS
    # ========================================================

    st.subheader(
        "Safety Monitoring"
    )


    s1, s2 = st.columns(2)


    if (
        egt_value
        >=
        CRITICAL_EGT_C
    ):

        s1.error(
            f"EGT: {egt_value:.1f} °C "
            f"(Critical limit: {CRITICAL_EGT_C:.0f} °C)"
        )

    else:

        s1.success(
            f"EGT: {egt_value:.1f} °C "
            f"(Limit: {CRITICAL_EGT_C:.0f} °C)"
        )


    if (
        vibration_value
        >=
        CRITICAL_VIBRATION_MM_S
    ):

        s2.error(
            f"Vibration: {vibration_value:.2f} mm/s "
            f"(Critical limit: "
            f"{CRITICAL_VIBRATION_MM_S:.1f} mm/s)"
        )

    else:

        s2.success(
            f"Vibration: {vibration_value:.2f} mm/s "
            f"(Limit: "
            f"{CRITICAL_VIBRATION_MM_S:.1f} mm/s)"
        )


    # ========================================================
    # FAULT DIAGNOSIS DETAILS
    # ========================================================

    if (
        state == "Fault/Degraded"
        and
        fault_scores
    ):

        with st.expander(
            "🔍 Fault Diagnosis Details"
        ):

            fault_table = pd.DataFrame(
                {
                    "Fault Type":
                        list(
                            fault_scores.keys()
                        ),

                    "Diagnostic Score":
                        list(
                            fault_scores.values()
                        )
                }
            )


            fault_table = (
                fault_table.sort_values(
                    "Diagnostic Score",
                    ascending=False
                )
            )


            st.dataframe(
                fault_table,
                use_container_width=True,
                hide_index=True
            )


    # ========================================================
    # CURRENT OPERATING CONDITIONS
    # ========================================================

    st.subheader(
        "Current Operating Conditions"
    )


    d1, d2, d3, d4 = st.columns(4)


    d1.metric(
        "Throttle",
        f"{latest['Throttle_Position_pct']:.1f}%"
    )


    d2.metric(
        "Airspeed",
        f"{latest['Airspeed_kmh']:.1f} km/h"
    )


    d3.metric(
        "Altitude",
        f"{latest['Altitude_m']:.0f} m"
    )


    current_ambient = (
        st.session_state.get(
            "ambient",
            input_ambient
        )
    )


    d4.metric(
        "Ambient Temperature",
        f"{current_ambient:.1f} °C"
    )


    # ========================================================
    # SENSOR GRAPHS
    # ========================================================

    if (
        sim_df is not None
        and
        "Time" in sim_df.columns
    ):

        st.subheader(
            "Digital Twin Sensor Trends"
        )


        left, right = st.columns(2)


        with left:


            if (
                "Engine_RPM"
                in sim_df.columns
            ):

                st.plotly_chart(

                    trend(
                        sim_df,
                        "Engine_RPM",
                        "Engine RPM",
                        "RPM"
                    ),

                    use_container_width=True
                )


            if (
                "Vibration_mm_s"
                in sim_df.columns
            ):

                st.plotly_chart(

                    trend(
                        sim_df,
                        "Vibration_mm_s",
                        "Engine Vibration",
                        "mm/s"
                    ),

                    use_container_width=True
                )


            if (
                "OilPressure"
                in sim_df.columns
            ):

                st.plotly_chart(

                    trend(
                        sim_df,
                        "OilPressure",
                        "Oil Pressure",
                        "Pressure"
                    ),

                    use_container_width=True
                )


            if (
                "ElectricalVoltage"
                in sim_df.columns
            ):

                st.plotly_chart(

                    trend(
                        sim_df,
                        "ElectricalVoltage",
                        "Electrical Voltage",
                        "V"
                    ),

                    use_container_width=True
                )


        with right:


            if (
                "EGT_C"
                in sim_df.columns
            ):

                st.plotly_chart(

                    trend(
                        sim_df,
                        "EGT_C",
                        "Exhaust Gas Temperature",
                        "°C"
                    ),

                    use_container_width=True
                )


            if (
                "CHT_C"
                in sim_df.columns
            ):

                st.plotly_chart(

                    trend(
                        sim_df,
                        "CHT_C",
                        "Cylinder Head Temperature",
                        "°C"
                    ),

                    use_container_width=True
                )


            if (
                "Fuel_Flow_Lph"
                in sim_df.columns
            ):

                st.plotly_chart(

                    trend(
                        sim_df,
                        "Fuel_Flow_Lph",
                        "Fuel Flow",
                        "L/h"
                    ),

                    use_container_width=True
                )


            if (
                "OilTemp"
                in sim_df.columns
            ):

                st.plotly_chart(

                    trend(
                        sim_df,
                        "OilTemp",
                        "Oil Temperature",
                        "°C"
                    ),

                    use_container_width=True
                )


            if (
                "InjectionTiming"
                in sim_df.columns
            ):

                st.plotly_chart(

                    trend(
                        sim_df,
                        "InjectionTiming",
                        "Injection Timing",
                        "Timing"
                    ),

                    use_container_width=True
                )


# ============================================================
# SENSOR DATA PAGE
# ============================================================

elif page == "Sensor Data":

    st.title(
        "Live Digital Twin Sensor Data"
    )


    sim_df = (
        load_simulation_data()
    )


    if sim_df is None:

        st.warning(
            "Run the Digital Twin first."
        )


    else:

        st.dataframe(
            sim_df,
            use_container_width=True
        )


# ============================================================
# ABOUT PAGE
# ============================================================

elif page == "About":

    st.title(
        "About Aero Engine Digital Twin"
    )


    st.write(
        """
        This project combines a physics-based
        MATLAB/Simulink aero piston engine Digital Twin
        with AI-based engine health monitoring.

        The system uses two layers of protection:

        1. AI-based predictive health monitoring
        2. Critical sensor safety-limit monitoring

        The dashboard provides:

        • Virtual engine sensor values

        • Engine condition

        • Fault probability

        • Remaining Useful Time

        • Fault diagnosis

        • Critical safety alerts

        • Maintenance recommendations

        • Sensor trend graphs

        The safety override ensures that critical
        sensor conditions are not ignored even if
        the AI classifier has not yet crossed its
        fault-probability threshold.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")


st.caption(
    "Aero Engine Digital Twin | "
    "MATLAB/Simulink + AI + ML + Streamlit"
)