import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")

st.title("❤️ Heart Disease Prediction System")

# ===============================
# STEP 1: LOAD DATA
# ===============================
df = pd.read_csv("heart.csv")

st.write("Dataset Columns:", df.columns)

# ===============================
# STEP 2: AUTO-DETECT TARGET COLUMN
# ===============================
# Assumption: target is the LAST column (true for most heart datasets)
target_col = df.columns[-1]

st.success(f"Target column detected: {target_col}")

# ===============================
# STEP 3: FEATURES & TARGET
# ===============================
X = df.drop(columns=[target_col])
y = df[target_col]

# ===============================
# STEP 4: TRAIN-TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# STEP 5: SCALING
# ===============================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===============================
# STEP 6: MODEL TRAINING
# ===============================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ===============================
# STEP 7: USER INPUT (AUTO GENERATED)
# ===============================
st.sidebar.header("Enter Patient Details")

input_data = []
for col in X.columns:
    value = st.sidebar.number_input(
        label=col,
        min_value=float(df[col].min()),
        max_value=float(df[col].max()),
        value=float(df[col].mean())
    )
    input_data.append(value)

input_array = np.array([input_data])
input_scaled = scaler.transform(input_array)

# ===============================
# STEP 8: PREDICTION
# ===============================
if st.button("Predict"):
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")

    st.write(f"Probability: {probability * 100:.2f}%")

# ===============================
# STEP 9: MODEL ACCURACY
# ===============================
accuracy = model.score(X_test, y_test)
st.sidebar.write(f"Model Accuracy: {accuracy * 100:.2f}%")
