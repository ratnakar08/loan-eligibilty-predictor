import streamlit as st
import joblib
import pandas as pd
import os

# Set page config
st.set_page_config(page_title="Loan Eligibility Prediction", page_icon="🏦", layout="centered")

@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "loan_model.pkl")
    try:
        model = joblib.load(model_path)
        return model
    except FileNotFoundError:
        return None

model = load_model()

def get_cibil_analysis(score):
    if score >= 750:
        return "Excellent score. Highly favorable for loan approval."
    elif 650 <= score < 750:
        return "Fair score. Approval depends highly on income and debt ratio."
    else:
        return "Poor score. Approval is very unlikely unless backed by enormous income and low debt."

st.title("🏦 Loan Eligibility Prediction")
st.markdown("Powered by Advanced Machine Learning algorithms")

if model is None:
    st.error("Model file not found. Ensure `train_model.py` has been run.")
    st.stop()

with st.form("prediction_form"):
    st.subheader("Personal Details")
    col1, col2 = st.columns(2)
    with col1:
        age_input = st.number_input("Age", min_value=18, max_value=100, value=35)
    with col2:
        education_input = st.selectbox("Education Level", ["High School", "Bachelors", "Masters", "PhD"])

    st.subheader("Financial Summary")
    col3, col4 = st.columns(2)
    with col3:
        income_input = st.number_input("Annual Income ($)", min_value=0.0, value=75000.0, step=1000.0)
    with col4:
        employment_input = st.selectbox("Employment Status", ["Salaried", "Self-Employed", "Unemployed"])

    st.subheader("Loan Specifics")
    col5, col6 = st.columns(2)
    with col5:
        loan_amt_input = st.number_input("Loan Amount ($)", min_value=0.0, value=25000.0, step=500.0)
    with col6:
        loan_term_input = st.selectbox("Loan Term (Months)", [12, 24, 36, 48, 60, 72], index=2)

    st.subheader("Credit Health (Major Factor)")
    cibil_input = st.slider("CIBIL Score", min_value=300, max_value=900, value=750)
    
    col7, col8 = st.columns(2)
    with col7:
        dti_input = st.number_input("Debt-to-Income Ratio (%)", min_value=0.0, max_value=100.0, value=30.0)
    with col8:
        default_input = st.selectbox("Past Defaults?", ["No", "Yes"])

    submit_button = st.form_submit_button("Predict Eligibility", use_container_width=True)

if submit_button:
    input_data = pd.DataFrame([{
        "Age": int(age_input),
        "Annual_Income": float(income_input),
        "Loan_Amount": float(loan_amt_input),
        "Loan_Term_Months": int(loan_term_input),
        "CIBIL_Score": int(cibil_input),
        "Employment_Status": employment_input,
        "Education_Level": education_input,
        "Debt_to_Income_Ratio": float(dti_input),
        "Past_Default": default_input
    }])

    try:
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]
        
        # Check classes dynamically
        classes = list(model.classes_)
        if "Yes" in classes:
            yes_index = classes.index("Yes")
            probability = prediction_proba[yes_index] * 100
        else:
            # Fallback if "Yes" isn't a class
            probability = prediction_proba.max() * 100

        st.markdown("---")
        st.header("Prediction Result")
        
        if prediction == "Yes":
            st.success(f"**Approved** (Validation Confidence: {probability:.2f}%)")
        else:
            st.error(f"**Rejected** (Approval Probability: {probability:.2f}%)")
            
        st.info(f"**Credit Analysis:** {get_cibil_analysis(cibil_input)}")
        
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
