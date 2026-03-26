import streamlit as st
from heart_disease_prediction import HeartDiseasePredictor

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(page_title="Heart Disease Predictor", layout="wide")

# ----------------------------
# Custom Styling
# ----------------------------
st.markdown("""
    <style>
    .main-title {
        font-size: 40px;
        font-weight: bold;
        text-align: center;
        color: #e63946;
    }
    .card {
        padding: 20px;
        border-radius: 15px;
        background-color: #f8f9fa;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------------------
# Load Model
# ----------------------------
@st.cache_resource
def load_model():
    predictor = HeartDiseasePredictor()
    predictor.train()
    return predictor

predictor = load_model()

# ----------------------------
# Title
# ----------------------------
st.markdown('<p class="main-title">❤️ Heart Disease Prediction System</p>', unsafe_allow_html=True)

# ----------------------------
# Layout
# ----------------------------
col1, col2 = st.columns([1, 2])

# ----------------------------
# Left Panel (Inputs)
# ----------------------------
with col1:
    st.markdown("### 👤 Patient Info")

    age = st.slider("Age", 10, 100, 30)
    sex = st.radio("Sex", ["Male", "Female"])

    st.markdown("### 🩺 Symptoms")

    chest_pain = st.slider("Chest Pain", 0, 10, 5)
    shortness_of_breath = st.slider("Shortness of Breath", 0, 10, 5)
    palpitations = st.slider("Palpitations", 0, 10, 5)
    fatigue = st.slider("Fatigue", 0, 10, 5)
    dizziness = st.slider("Dizziness", 0, 10, 5)
    nausea = st.slider("Nausea", 0, 10, 3)
    sweating = st.slider("Sweating", 0, 10, 5)
    jaw_neck_back_pain = st.slider("Jaw/Neck/Back Pain", 0, 10, 2)
    arm_shoulder_pain = st.slider("Arm/Shoulder Pain", 0, 10, 4)
    anxiety = st.slider("Anxiety", 0, 10, 5)

    predict_btn = st.button("🔍 Analyze Risk", use_container_width=True)

# ----------------------------
# Right Panel (Results)
# ----------------------------
with col2:

    if predict_btn:

        symptoms = {
            "chest_pain": chest_pain,
            "shortness_of_breath": shortness_of_breath,
            "palpitations": palpitations,
            "fatigue": fatigue,
            "dizziness": dizziness,
            "nausea": nausea,
            "sweating": sweating,
            "jaw_neck_back_pain": jaw_neck_back_pain,
            "arm_shoulder_pain": arm_shoulder_pain,
            "anxiety": anxiety
        }

        result = predictor.predict(symptoms)

        prob = float(result["probability"])
        percent = int(prob * 100)
        risk = result["risk_level"]

        # ----------------------------
        # Risk Display
        # ----------------------------
        st.markdown("### 📊 Risk Assessment")

        st.progress(percent)

        if risk == "High Risk":
            st.error(f"⚠️ HIGH RISK ({percent}%)")
        elif risk == "Moderate Risk":
            st.warning(f"⚠️ MODERATE RISK ({percent}%)")
        else:
            st.success(f"✅ LOW RISK ({percent}%)")

        # ----------------------------
        # Disease Suggestion
        # ----------------------------
        st.markdown("### 🩺 Possible Condition")

        conditions = []

        if chest_pain >= 7 and arm_shoulder_pain >= 6 and sweating >= 6 and age >= 40:
            conditions.append("❤️ Heart Attack")

        if palpitations >= 7 and dizziness >= 6:
            conditions.append("💓 Arrhythmia")

        if fatigue >= 7 and shortness_of_breath >= 7:
            conditions.append("🫀 Coronary Artery Disease")

        if chest_pain >= 6 and shortness_of_breath >= 5:
            conditions.append("⚠️ Angina")

        if anxiety >= 7 and palpitations >= 6:
            conditions.append("⚡ Stress-related Cardiac Issue")

        if sex == "Female" and nausea >= 6 and fatigue >= 7:
            conditions.append("⚠️ Atypical Female Symptoms")

        if not conditions:
            conditions.append("🩺 General Heart Risk")

        for c in conditions:
            st.info(c)

        # ----------------------------
        # Recommendations
        # ----------------------------
        st.markdown("### 💡 Recommendations")

        for rec in result["recommendations"]:
            st.write(f"✔ {rec}")

        # ----------------------------
        # Feature Importance Chart
        # ----------------------------
        st.markdown("### 📈 Symptom Impact")

        st.bar_chart(result["feature_importance"])