import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="PCOS Prediction", page_icon="🩺")

st.title("🩺 PCOS Prediction System")
st.write("Predict PCOS using Machine Learning")

# Load saved models
models = {
    "Logistic Regression": joblib.load("Logistic_model.pkl"),
    "SVM": joblib.load("svm_model.pkl"),
    "Naive Bayes": joblib.load("naivebayes_model.pkl"),
    "Decision Tree": joblib.load("decisiontree_model.pkl")
}

# Load feature names
features = joblib.load("feature.pkl")

# Select model
model_name = st.selectbox(
    "Select Machine Learning Model",
    list(models.keys())
)

model = models[model_name]

st.subheader("Enter Patient Details")

# Patient inputs
patient_data = {}

for feature in features:
    patient_data[feature] = st.number_input(
        feature,
        value=0.0,
        format="%.2f"
    )

# Convert inputs into DataFrame
input_df = pd.DataFrame([patient_data], columns=features)

# Prediction
if st.button("Predict PCOS"):

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.error("PCOS Detected")
    else:
        st.success("No PCOS Detected")

    # Prediction probability
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_df)[0][1]

        st.write(
            f"Predicted PCOS Probability: {probability * 100:.2f}%"
        )

# Model comparison
st.subheader("Model Comparison")

results = pd.read_csv("results.csv")

st.dataframe(results)

st.bar_chart(
    results.set_index("Model")["ROC AUC"]
)
