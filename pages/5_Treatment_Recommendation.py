import streamlit as st
import pandas as pd
from dataloader import load_data

st.set_page_config(layout="wide")
st.title("Treatment Recommendation System")

df, _ = load_data()

# -------------------------------
# Description
# -------------------------------
st.markdown("""
This module provides treatment recommendations based on the predicted disease 
and severity level. The recommendations are derived from historical data patterns.
""")

st.divider()

# -------------------------------
# User Input
# -------------------------------
st.header("Select Patient Condition")

col1, col2 = st.columns(2)

with col1:
    diagnosis = st.selectbox("Diagnosis", sorted(df['Diagnosis'].unique()))

with col2:
    severity = st.selectbox("Severity Level", sorted(df['Severity'].unique()))

# -------------------------------
# Recommendation Logic
# -------------------------------
st.header("Recommended Treatment Plan")

# Filter dataset
filtered_df = df[
    (df['Diagnosis'] == diagnosis) & 
    (df['Severity'] == severity)
]

if not filtered_df.empty:
    # Get most common treatment
    treatment = filtered_df['Treatment_Plan'].mode()[0]

    st.success(f"Recommended Treatment: {treatment}")

    st.info("""
    This recommendation is based on historical patient data with similar 
    diagnosis and severity levels.
    """)

else:
    st.warning("No exact match found. Showing general recommendation.")

    # fallback
    general_treatment = df[df['Diagnosis'] == diagnosis]['Treatment_Plan'].mode()[0]
    st.success(f"General Treatment: {general_treatment}")

st.divider()

# -------------------------------
# Additional Insights
# -------------------------------
st.header("Additional Insights")

count_cases = len(filtered_df)
st.metric("Similar Cases Found", count_cases)

st.markdown("""
- Recommendations are derived using majority patterns in the dataset  
- Higher severity cases generally require stronger treatment plans  
- This system acts as a decision-support tool and not a replacement for medical professionals  
""")