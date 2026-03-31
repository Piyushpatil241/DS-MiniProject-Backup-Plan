import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from dataloader import load_data
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(layout="wide")
st.title("Model Training & Evaluation")

df, _ = load_data()

# -------------------------------
# Feature Selection
# -------------------------------
X = df.drop(['Patient_ID', 'Diagnosis', 'Treatment_Plan', 'Severity'], axis=1)
y = df['Diagnosis']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Train Models
# -------------------------------
st.header("Training Models")

dt_model = DecisionTreeClassifier(random_state=42)
rf_model = RandomForestClassifier(random_state=42)

dt_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

# Predictions
dt_pred = dt_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

# Accuracy
dt_acc = accuracy_score(y_test, dt_pred)
rf_acc = accuracy_score(y_test, rf_pred)

# -------------------------------
# Metrics Display
# -------------------------------
st.header("Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Decision Tree Accuracy", f"{dt_acc:.2%}")

with col2:
    st.metric("Random Forest Accuracy", f"{rf_acc:.2%}")

st.divider()

# -------------------------------
# Model Comparison Table
# -------------------------------
st.header("Model Comparison")

comparison_df = pd.DataFrame({
    "Model": ["Decision Tree", "Random Forest"],
    "Accuracy": [dt_acc, rf_acc]
})

st.dataframe(comparison_df, use_container_width=True)

# -------------------------------
# Confusion Matrix (Random Forest)
# -------------------------------
st.header("Confusion Matrix (Random Forest)")

cm = confusion_matrix(y_test, rf_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)

st.divider()

# -------------------------------
# Feature Importance
# -------------------------------
st.header("Feature Importance (Random Forest)")

importance = rf_model.feature_importances_
features = X.columns

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

fig2, ax2 = plt.subplots(figsize=(10, 5))
sns.barplot(data=importance_df, x="Importance", y="Feature", ax=ax2)

st.pyplot(fig2)

st.divider()

# -------------------------------
# Insight Section
# -------------------------------
st.header("Insights")

st.markdown("""
- Random Forest generally performs better due to ensemble learning  
- Decision Tree is simpler but prone to overfitting  
- Feature importance shows which patient attributes influence diagnosis most  
""")