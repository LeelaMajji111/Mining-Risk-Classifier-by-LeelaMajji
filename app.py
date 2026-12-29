
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="MineSafe",
    page_icon="⛏️",
    layout="wide"
)

# --------------------------------
# 2. LOAD TRAINED MODELS
# --------------------------------

@st.cache_resource
def load_models():
    model = joblib.load("xgboost_model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    explainer = shap.TreeExplainer(model)

    return model, preprocessor, explainer


model, preprocessor, explainer = load_models()

# --------------------------------
# 3. APPLICATION HEADER
# --------------------------------

st.title("⛏️ MineSafe")

st.subheader(
    "ML-Based Mining Seismic Hazard Prediction"
)

st.write(
    "An experimental machine learning system "
    "for predicting high-energy seismic bumps "
    "in the following mining shift."
)

st.info(
    "Research prototype only. Not a certified "
    "mine safety or emergency warning system."
)

st.divider()

# --------------------------------
# 4. INPUT FORM
# --------------------------------

st.header("Mining Seismic Measurements")

st.write("Enter the mining shift measurements below.")

with st.form("mining_input_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Seismic Measurements")

        seismic = st.selectbox("Seismic", ["a", "b"])

        seismoacoustic = st.selectbox(
            "Seismoacoustic", ["a", "b", "c"]
        )

        shift = st.selectbox("Shift", ["N", "W"])

        ghazard = st.selectbox(
            "Geophone Hazard", ["a", "b", "c"]
        )

        genergy = st.number_input(
            "Genergy", min_value=0.0
        )

        gpuls = st.number_input(
            "Gpuls", min_value=0.0
        )

        gdenergy = st.number_input(
            "Gdenergy", min_value=0.0
        )

        gdpuls = st.number_input(
            "Gdpuls", min_value=0.0
        )

    with col2:

        st.subheader("Bump Measurements")

        nbumps = st.number_input(
            "Nbumps", min_value=0, step=1
        )

        nbumps2 = st.number_input(
            "Nbumps2", min_value=0, step=1
        )

        nbumps3 = st.number_input(
            "Nbumps3", min_value=0, step=1
        )

        nbumps4 = st.number_input(
            "Nbumps4", min_value=0, step=1
        )

        nbumps5 = st.number_input(
            "Nbumps5", min_value=0, step=1
        )

        energy = st.number_input(
            "Energy", min_value=0.0
        )

        maxenergy = st.number_input(
            "Maxenergy", min_value=0.0
        )

    submit = st.form_submit_button(
        "Predict Seismic Hazard",
        use_container_width=True
    )

# --------------------------------
# 5. PREDICTION
# --------------------------------

if submit:

    input_data = pd.DataFrame([{
        "seismic": seismic,
        "seismoacoustic": seismoacoustic,
        "shift": shift,
        "ghazard": ghazard,
        "genergy": genergy,
        "gpuls": gpuls,
        "gdenergy": gdenergy,
        "gdpuls": gdpuls,
        "nbumps": nbumps,
        "nbumps2": nbumps2,
        "nbumps3": nbumps3,
        "nbumps4": nbumps4,
        "nbumps5": nbumps5,
        "energy": energy,
        "maxenergy": maxenergy
    }])

    # Apply preprocessing
    processed_data = preprocessor.transform(input_data)

    # Predict probability
    probability = model.predict_proba(
        processed_data
    )[0][1]

    # Validation-selected threshold must be confirmed
    threshold = 0.3

    prediction = int(probability >= threshold)

    # --------------------------------
    # 6. PREDICTION DASHBOARD
    # --------------------------------

    st.divider()

    st.header("MineSafe Prediction Dashboard")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Class 1 Probability",
            f"{probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Selected Threshold",
            f"{threshold * 100:.0f}%"
        )

    if prediction == 1:

        st.error(
            "Potential high-energy bump predicted. "
            "Further assessment is required."
        )

    else:

        st.success(
            "Class 0 predicted. "
            "The model did not identify a positive prediction."
        )

    st.caption(
        "Experimental research prototype. "
        "This prediction must not be used as a substitute "
        "for official mine safety procedures."
    )

    # --------------------------------
    # 7. SHAP EXPLAINABILITY
    # --------------------------------

    st.divider()

    st.header("Why did the model make this prediction?")

    shap_values = explainer.shap_values(
        processed_data
    )

    feature_names = preprocessor.get_feature_names_out()

    explanation = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": shap_values[0]
    })

    explanation["Absolute Impact"] = abs(
        explanation["SHAP Value"]
    )

    explanation = explanation.sort_values(
        by="Absolute Impact",
        ascending=False
    )

    # Top 5 features
    st.subheader("Top 5 Influential Features")

    st.dataframe(
        explanation.head(5),
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------
    # 8. SHAP VISUALIZATION
    # --------------------------------

    st.subheader("Feature Impact Visualization")

    top_features = explanation.head(10).sort_values(
        by="SHAP Value"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.barh(
        top_features["Feature"],
        top_features["SHAP Value"]
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1
    )

    ax.set_xlabel("SHAP Value")

    ax.set_title(
        "Individual Prediction - Feature Contributions"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

# --------------------------------
# 9. ABOUT MINESAFE
# --------------------------------

st.divider()

with st.expander("About MineSafe"):

    st.write("""
    MineSafe is an ML-based mining seismic hazard
    prediction research prototype.

    **Dataset:** UCI Seismic Bumps Dataset

    **Machine Learning Algorithm:** XGBoost

    **Explainability:** SHAP

    **Objective:** Predict whether a high-energy
    seismic bump will occur in the following shift.

    **Evaluation:** Precision, Recall, F1-score,
    PR-AUC and Confusion Matrix.
    """)

st.caption(
    "MineSafe | Experimental Machine Learning Project"
)
