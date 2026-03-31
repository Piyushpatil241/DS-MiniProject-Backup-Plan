import pandas as pd
import streamlit as st
from sklearn.preprocessing import OneHotEncoder

@st.cache_data
def load_data():
    df = pd.read_csv("data/disease_diagnosis.csv")

    
    
    # Split Blood Pressure
    bp_split = df['Blood_Pressure_mmHg'].str.split('/', expand=True)
    df['BP_Systolic'] = bp_split[0].astype(int)
    df['BP_Diastolic'] = bp_split[1].astype(int)
    
    categorical_cols = ['Gender', 'Symptom_1', 'Symptom_2', 'Symptom_3']

    # Drop original column
    df = df.drop(columns=['Blood_Pressure_mmHg'])

    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

    encoded_data = encoder.fit_transform(df[categorical_cols])
    encoded_df = pd.DataFrame(
        encoded_data,
        columns=encoder.get_feature_names_out(categorical_cols)
    )

    df = df.drop(columns=categorical_cols)
    df = pd.concat([df, encoded_df], axis=1)

    return df, encoder