import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dataloader import load_data

st.set_page_config(layout="wide")
st.title("Data Exploration")

df, _ = load_data()

# -------------------------------
# Dataset Preview
# -------------------------------
st.header("Dataset Preview")
st.dataframe(df.head(), use_container_width=True)

# -------------------------------
# Basic Info
# -------------------------------
st.header("Basic Information")

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Records", df.shape[0])
    st.metric("Total Features", df.shape[1])

with col2:
    st.metric("Unique Diagnoses", df['Diagnosis'].nunique())
    st.metric("Unique Severity Levels", df['Severity'].nunique())

st.divider()

# -------------------------------
# Statistical Summary
# -------------------------------
st.header("Statistical Summary")
st.dataframe(df.describe(), use_container_width=True)

st.divider()

# -------------------------------
# Visualizations
# -------------------------------
st.header("Visual Analysis")

# ---- Age Distribution
st.subheader("Age Distribution")
fig1, ax1 = plt.subplots()
sns.histplot(df['Age'], kde=True, ax=ax1)
st.pyplot(fig1)

# ---- Heart Rate
st.subheader("Heart Rate Distribution")
fig2, ax2 = plt.subplots()
sns.histplot(df['Heart_Rate_bpm'], kde=True, ax=ax2)
st.pyplot(fig2)

# ---- Temperature
st.subheader("Body Temperature Distribution")
fig3, ax3 = plt.subplots()
sns.histplot(df['Body_Temperature_C'], kde=True, ax=ax3)
st.pyplot(fig3)

# ---- Diagnosis Count
st.subheader("Diagnosis Distribution")
fig4, ax4 = plt.subplots()
df['Diagnosis'].value_counts().plot(kind='bar', ax=ax4)
ax4.set_ylabel("Count")
st.pyplot(fig4)

# ---- Severity Count
st.subheader("Severity Distribution")
fig5, ax5 = plt.subplots()
df['Severity'].value_counts().plot(kind='bar', ax=ax5)
ax5.set_ylabel("Count")
st.pyplot(fig5)

st.divider()

# -------------------------------
# Correlation Heatmap
# -------------------------------
st.header("Correlation Analysis")

# Select only numeric columns
numeric_df = df.select_dtypes(include=['int64', 'float64'])

# fig6, ax6 = plt.subplots(figsize=(10, 6))
# sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', ax=ax6)
# st.pyplot(fig6)

corr_matrix = numeric_df.corr()

# Display as table
st.dataframe(corr_matrix)

# -------------------------------
# Insights
# -------------------------------
st.header("Key Insights")

st.markdown("""
- Vital signs such as heart rate, temperature, and oxygen levels play an important role in diagnosis  
- Certain features show strong correlation, useful for model training  
- Class distribution helps understand dataset balance  
""")