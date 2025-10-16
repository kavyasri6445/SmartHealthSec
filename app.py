import streamlit as st
import pandas as pd
import joblib
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np

st.set_page_config(
    page_title="SmartHealthSec — IoT Threat Detector",
    page_icon="🩺",
    layout="wide",
)

# -------------------- DARK HOSPITAL THEME --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800;900&display=swap');

/* Global dark background */
[data-testid="stAppViewContainer"] {
    font-family: 'Poppins', sans-serif;
    background: linear-gradient(135deg, #051937, #0a2a53, #153c6d, #1d4e89);
    color: white !important;
    font-size: 22px !important;
}

/* Universal white text */
.stMarkdown, .stText, .stDataFrame, .stPlotlyChart, [data-testid="stHeader"] * {
    color: white !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b274b, #123763, #18497c);
    color: white !important;
    font-size: 1.4em !important;
}
.sidebar-title {
    font-size: 3.6em;
    font-weight: 900;
    text-align: center;
    color: white !important;
}
.sidebar-sub {
    font-size: 1.7em;
    text-align: center;
    color: #d4e8ff !important;
}
.stRadio label {
    color: white !important;
    font-size: 1.6em !important;
    font-weight: 600 !important;
}

/* Header */
.main-title {
    text-align: center;
    font-size: 5.2em !important;
    font-weight: 900;
    color: white !important;
    margin-top: 10px;
    margin-bottom: 0;
}
.sub-text {
    text-align: center;
    font-size: 2.3em !important;
    color: #b0d7ff !important;
    margin-bottom: 20px;
}

/* White underline under title */
hr {
    border: none;
    height: 1.5px;
    background-color: rgba(255,255,255,0.6);
    width: 30%;
    margin: 0 auto 25px auto;
    border-radius: 10px;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg, #2196f3, #42a5f5);
    color: white !important;
    font-weight: 700;
    border-radius: 14px;
    padding: 1em 2.5em;
    border: none;
    font-size: 1.6em;
    transition: 0.2s ease-in-out;
}
.stButton>button:hover {
    background: linear-gradient(90deg, #42a5f5, #64b5f6);
    transform: scale(1.05);
}

/* File uploader (light blue zone on dark bg) */
[data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(180deg, #1a4d8c, #256ac0);
    border: 2px dashed #aee6ff;
    border-radius: 18px;
    padding: 1.5em !important;
    min-height: 130px !important;
    display: flex;
    align-items: center;
    justify-content: center;
}
[data-testid="stFileUploaderDropzone"] * {
    color: white !important;
    font-size: 1.3em !important;
    font-weight: 600 !important;
}
[data-testid="stFileUploaderLabel"] {
    color: white !important;
    font-size: 1.8em !important;
    font-weight: 700;
}

/* Content box */
.content-box {
    background: rgba(255,255,255,0.1);
    padding: 50px;
    border-radius: 30px;
    font-size: 1.3em !important;
    color: white !important;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    backdrop-filter: blur(8px);
}

/* Footer */
.footer {
    text-align: center;
    color: #d0e6ff !important;
    margin-top: 40px;
    font-size: 1.4em;
    background: rgba(255,255,255,0.1);
    border-radius: 15px;
    padding: 15px;
    font-weight: 500;
}

/* Text inside content */
.content-box p, .content-box li, .content-box h3, .content-box h4 {
    color: #f3f8ff !important;
    font-size: 1.2em !important;
}
</style>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------
st.sidebar.markdown('<h1 class="sidebar-title">🏥 SmartHealthSec</h1>', unsafe_allow_html=True)
st.sidebar.markdown('<p class="sidebar-sub">AI IoT Threat Detector</p>', unsafe_allow_html=True)

page = st.sidebar.radio(
    "📍 Navigate to:",
    ["🏠 Home", "📤 Upload & Predict", "📊 Visualization & Results", "ℹ️ About Project"],
)

st.sidebar.markdown("---")
st.sidebar.info("SmartHealthSec © 2025 | AI for Secure Healthcare")

# -------------------- LOAD MODEL --------------------
try:
    model = keras.models.load_model("iot_model.h5")
    scaler = joblib.load("scaler.pkl")
    CLASSES = ["Normal", "Intrusion"]
    TIMESTEPS = 1
except:
    st.error("⚠️ Model or scaler not found! Please ensure both files exist.")
    st.stop()

# -------------------- HEADER --------------------
st.markdown('<p class="main-title">SmartHealthSec</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-text">AI-Powered IoT Threat Detection for Smart Healthcare Systems</p>', unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# -------------------- HOME --------------------
if page == "🏠 Home":
    st.markdown('<div class="content-box">', unsafe_allow_html=True)
    st.markdown("### 📘 Project Overview")
    st.write("""
    **SmartHealthSec** is a Deep Learning–based system designed to secure IoT-enabled healthcare networks.  
    It uses **Neural Networks** to detect cyber threats in hospital IoT devices, ensuring secure and smart healthcare operations.

    ### 💡 Features
    - 🧠 Deep Neural Network intrusion detection  
    - 🩺 Real-time IoT threat monitoring  
    - 📊 Visual analytics for decision making  
    - 💻 Modern, hospital-friendly UI
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------- UPLOAD & PREDICT --------------------
elif page == "📤 Upload & Predict":
    st.markdown('<div class="content-box">', unsafe_allow_html=True)
    st.markdown("### 📤 Upload IoT Dataset")
    uploaded_file = st.file_uploader("📁 Choose your IoT Data CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.markdown("### 📄 Uploaded Data Preview")
        st.dataframe(df.head(), use_container_width=True)

        if "Label" in df.columns:
            df = df.drop("Label", axis=1)
        elif "label" in df.columns:
            df = df.drop("label", axis=1)

        if st.button("🔍 Predict Threats"):
            with st.spinner("Analyzing and predicting threats..."):
                try:
                    X_scaled = scaler.transform(df.values)
                    n_features = X_scaled.shape[1]
                    X_reshaped = X_scaled.reshape((X_scaled.shape[0], TIMESTEPS, n_features))
                    preds = model.predict(X_reshaped)
                    labels_idx = np.argmax(preds, axis=1)
                    confidences = np.max(preds, axis=1)

                    df["Prediction"] = [CLASSES[idx] for idx in labels_idx]
                    df["Confidence"] = confidences.round(4)

                    st.session_state["results"] = df
                    st.success("✅ Prediction Completed Successfully!")
                    st.dataframe(df.head(10), use_container_width=True)
                    st.balloons()
                    st.info("✅ Go to **Visualization & Results** for detailed charts.")
                except Exception as e:
                    st.error(f"Prediction failed. Error: {e}")
    else:
        st.info("👆 Please upload a CSV file to begin threat detection.")
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------- VISUALIZATION --------------------
elif page == "📊 Visualization & Results":
    st.markdown('<div class="content-box">', unsafe_allow_html=True)
    st.markdown("### 📊 Prediction Visualization")
    if "results" in st.session_state:
        df = st.session_state["results"]
        if "Prediction" not in df.columns:
            st.error("Prediction column missing. Run predictions first.")
        else:
            prediction_counts = df["Prediction"].value_counts()
            attack_count = prediction_counts.get("Intrusion", 0)
            normal_count = prediction_counts.get("Normal", 0)

            st.markdown(f"#### 🧠 Intrusions: **{attack_count}**")
            st.markdown(f"#### 🛡️ Normal: **{normal_count}**")

            col1, col2 = st.columns(2)
            with col1:
                labels = ["Normal", "Intrusion"]
                values = [normal_count, attack_count]
                colors = ["#64b5f6", "#ef5350"]

                fig, ax = plt.subplots(figsize=(7, 7))
                ax.pie(values, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors,
                       textprops={'fontsize': 14, 'color': 'white'})
                ax.axis("equal")
                st.pyplot(fig)

            with col2:
                intrusion_confidences = df[df["Prediction"] == "Intrusion"]["Confidence"]
                if not intrusion_confidences.empty:
                    fig2, ax2 = plt.subplots()
                    intrusion_confidences.plot(kind='hist', ax=ax2, bins=10, color='#ef5350', edgecolor='white')
                    ax2.set_title("Intrusion Confidence Scores", color='white')
                    ax2.set_xlabel("Confidence", color='white')
                    ax2.set_ylabel("Frequency", color='white')
                    ax2.tick_params(colors='white')
                    st.pyplot(fig2)
                else:
                    st.info("No intrusions detected to plot.")
    else:
        st.warning("⚠️ Please upload and predict first!")
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------- ABOUT --------------------
elif page == "ℹ️ About Project":
    st.markdown('<div class="content-box">', unsafe_allow_html=True)
    st.markdown("### ℹ️ About the Project")
    st.write("""
    **SmartHealthSec** leverages Deep Learning to detect intrusions in IoT-connected healthcare systems.  
    It employs **CNN-LSTM Hybrid Networks** for identifying malicious traffic in real-time.

    ### 🧩 Technologies Used
    - **Deep Learning:** TensorFlow / Keras  
    - **Frontend:** Streamlit  
    - **Data Handling:** Pandas & NumPy  
    - **Visualization:** Matplotlib
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------- FOOTER --------------------
st.markdown('<p class="footer">SmartHealthSec © 2025 | Deep Learning for Smarter Healthcare</p>', unsafe_allow_html=True)
