import streamlit as st
import pandas as pd
from dataloader import load_data
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(layout="wide")
st.title("Disease Prediction System")

# -------------------------------
# Load Data
# -------------------------------
df, encoder = load_data()

# -------------------------------
# Train Model
# -------------------------------
@st.cache_resource
def train_model(df):
    X = df.drop(['Patient_ID', 'Diagnosis', 'Treatment_Plan', 'Severity'], axis=1)
    y = df['Diagnosis']

    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)

    return model, X.columns

model, feature_columns = train_model(df)

# -------------------------------
# User Input
# -------------------------------
st.header("Enter Patient Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 0, 100, 25)
    gender = st.selectbox("Gender", ["Male", "Female"])

with col2:
    symptom1 = st.selectbox("Symptom 1", ["Fever", "Cough", "Cold", "Fatigue"])
    symptom2 = st.selectbox("Symptom 2", ["Fever", "Cough", "Cold", "Fatigue"])
    
with col3:
    symptom3 = st.selectbox("Symptom 3", ["Fever", "Cough", "Cold", "Fatigue"])

st.subheader("Vital Signs")

col4, col5, col6 = st.columns(3)

with col4:
    heart_rate = st.number_input("Heart Rate (bpm)", 40, 180, 80)

with col5:
    temperature = st.number_input("Body Temperature (°C)", 35.0, 42.0, 37.0)

with col6:
    oxygen = st.number_input("Oxygen Saturation (%)", 70, 100, 98)

col_bp1, col_bp2 = st.columns(2)

with col_bp1:
    bp_sys = st.number_input("Systolic BP", 80, 200, 120)

with col_bp2:
    bp_dia = st.number_input("Diastolic BP", 50, 130, 80)

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict Disease"):

    # Step 1: categorical input
    input_cat = pd.DataFrame({
        'Gender': [gender],
        'Symptom_1': [symptom1],
        'Symptom_2': [symptom2],
        'Symptom_3': [symptom3]
    })

    # Step 2: encode
    encoded_input = encoder.transform(input_cat)
    encoded_df = pd.DataFrame(
        encoded_input,
        columns=encoder.get_feature_names_out(['Gender', 'Symptom_1', 'Symptom_2', 'Symptom_3'])
    )

    # Step 3: numerical input
    input_num = pd.DataFrame({
        'Age': [age],
        'Heart_Rate_bpm': [heart_rate],
        'Body_Temperature_C': [temperature],
        'BP_Systolic': [bp_sys],
        'BP_Diastolic': [bp_dia],
        'Oxygen_Saturation_%': [oxygen]
    })

    # Step 4: combine
    final_input = pd.concat([input_num, encoded_df], axis=1)

    # Step 5: match training columns
    final_input = final_input.reindex(columns=feature_columns, fill_value=0)

    # Step 6: predict
    prediction = model.predict(final_input)[0]
    probability = model.predict_proba(final_input).max()

    # Output
    st.success(f"Predicted Disease: {prediction}")
    st.info(f"Confidence: {probability:.2%}")