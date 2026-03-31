import streamlit as st

st.set_page_config(layout="wide")

st.title("AI-Based Disease Diagnosis and Recommendation System")

st.markdown("---")

# Project Description
st.header("Project Overview")
st.write("""
This project presents an intelligent healthcare system that uses Machine Learning 
techniques to predict diseases based on patient symptoms and vital signs. 

The system analyzes inputs such as age, gender, symptoms, heart rate, body temperature, 
blood pressure, and oxygen saturation to provide accurate predictions and assist in 
early diagnosis.

In addition, the system also predicts the severity of the disease and suggests 
appropriate treatment plans, making it a complete decision-support tool for healthcare applications.
""")

# Objectives
st.header("Objectives")
st.markdown("""
- Predict disease based on symptoms and patient data  
- Classify severity levels (Mild, Moderate, Severe)  
- Provide treatment recommendations  
- Build an intelligent and interactive healthcare system  
""")

# Dataset Info
st.header("Dataset Description")
st.write("""
The dataset consists of patient health records with the following attributes:
""")

st.markdown("""
- Patient_ID  
- Age  
- Gender  
- Symptom_1, Symptom_2, Symptom_3  
- Heart_Rate_bpm  
- Body_Temperature_C  
- Blood_Pressure_mmHg  
- Oxygen_Saturation_%  
- Diagnosis (Target Variable)  
- Severity  
- Treatment_Plan  
""")

# Workflow
st.header("System Workflow")
st.markdown("""
1. Data Collection  
2. Data Preprocessing (Cleaning & Encoding)  
3. Model Training using Machine Learning  
4. Disease Prediction  
5. Severity Classification  
6. Treatment Recommendation  
""")

# Algorithms
st.header("Algorithms Used")
st.markdown("""
- Random Forest Classifier (Primary Model)  
- Decision Tree (for comparison)  
""")

# Features
st.header("Key Features")
st.markdown("""
- Real-time disease prediction  
- Severity classification  
- Intelligent treatment suggestions  
- Interactive Streamlit dashboard  
""")

st.markdown("---")

st.success("Use the sidebar to navigate through different modules of the system.")