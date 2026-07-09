import streamlit as st
import pandas as pd
import joblib

# ==========================================
# BACKEND PART: Jo models humne train kiye the, unko load karna
# ==========================================
model = joblib.load('catboost_churn_model.pkl')
scaler = joblib.load('scaler.pkl')
expected_features = joblib.load('features.pkl')

# ==========================================
# FRONTEND/UI PART: Screen par kya dikhega
# ==========================================
st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")

st.title("Telco Customer Churn Prediction 📉")
st.write("Enter the customer's details and check whether they will leave the company or not.")

# UI ke Dropdowns aur Input boxes (3 columns mein)
col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox('Gender', ['Male', 'Female'])
    SeniorCitizen = st.selectbox('Senior Citizen', [0, 1])
    Partner = st.selectbox('Partner', ['Yes', 'No'])
    Dependents = st.selectbox('Dependents', ['Yes', 'No'])
    tenure = st.number_input('Tenure (Months)', 0, 100, 12)
    PhoneService = st.selectbox('Phone Service', ['Yes', 'No'])

with col2:
    MultipleLines = st.selectbox('Multiple Lines', ['No phone service', 'No', 'Yes'])
    InternetService = st.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])
    OnlineSecurity = st.selectbox('Online Security', ['No', 'Yes', 'No internet service'])
    OnlineBackup = st.selectbox('Online Backup', ['No', 'Yes', 'No internet service'])
    DeviceProtection = st.selectbox('Device Protection', ['No', 'Yes', 'No internet service'])
    TechSupport = st.selectbox('Tech Support', ['No', 'Yes', 'No internet service'])

with col3:
    StreamingTV = st.selectbox('Streaming TV', ['No', 'Yes', 'No internet service'])
    StreamingMovies = st.selectbox('Streaming Movies', ['No', 'Yes', 'No internet service'])
    Contract = st.selectbox('Contract', ['Month-to-month', 'One year', 'Two year'])
    PaperlessBilling = st.selectbox('Paperless Billing', ['Yes', 'No'])
    PaymentMethod = st.selectbox('Payment Method', ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])
    MonthlyCharges = st.number_input('Monthly Charges', 0.0, 150.0, 50.0)
    TotalCharges = st.number_input('Total Charges', 0.0, 10000.0, 500.0)

# ==========================================
# LOGIC PART: Jab button press ho toh kya ho
# ==========================================
st.markdown("---")
if st.button('Predict Churn', use_container_width=True):
    # User ne jo form mein bhara, usko table (Dataframe) banana
    input_data = pd.DataFrame([{
        'gender': gender, 'SeniorCitizen': SeniorCitizen, 'Partner': Partner, 'Dependents': Dependents,
        'tenure': tenure, 'PhoneService': PhoneService, 'MultipleLines': MultipleLines,
        'InternetService': InternetService, 'OnlineSecurity': OnlineSecurity, 'OnlineBackup': OnlineBackup,
        'DeviceProtection': DeviceProtection, 'TechSupport': TechSupport, 'StreamingTV': StreamingTV,
        'StreamingMovies': StreamingMovies, 'Contract': Contract, 'PaperlessBilling': PaperlessBilling,
        'PaymentMethod': PaymentMethod, 'MonthlyCharges': MonthlyCharges, 'TotalCharges': TotalCharges
    }])

    # Model ke dimaag ke hisaab se data ko encode aur scale karna
    input_encoded = pd.get_dummies(input_data, drop_first=True)
    
    for col in expected_features:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
            
    input_encoded = input_encoded[expected_features]
    input_encoded[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.transform(input_encoded[['tenure', 'MonthlyCharges', 'TotalCharges']])

    # Result nikalna
    prediction = model.predict(input_encoded)
    probability = model.predict_proba(input_encoded)[0][1]

    # Result screen par dikhana
    if prediction[0] == 1:
        st.error(f"⚠️ **High Risk!** This customer is likely to leave the company. (Churn Probability: {probability*100:.2f}%)")
    else:
        st.success(f"✅ **Safe!** This customer is highly likely to stay. (Churn Probability: {probability*100:.2f}%)")
