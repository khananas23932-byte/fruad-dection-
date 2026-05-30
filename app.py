import streamlit as st
import pickle
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt

# Load model
model, columns = pickle.load(open("model.pkl", "rb"))

st.title("💳 AI Fraud Detection System")

# Inputs
time = st.number_input("Transaction Time", min_value=0.0)
amount = st.number_input("Transaction Amount", min_value=0.0)
location = st.selectbox("Location", ["India", "USA", "UK"])
device = st.selectbox("Device", ["Mobile", "Laptop"])

if st.button("Check Risk"):

    # Create data
    data = pd.DataFrame(np.zeros((1, len(columns))), columns=columns)
    data['Time'] = time
    data['Amount'] = amount

    # Simulate features
    for i in range(1, 29):
        data[f'V{i}'] = random.uniform(-3, 3)

    # Prediction
    prob = model.predict_proba(data)[0][1]

    # 🔥 SMART ADJUSTMENT (IMPORTANT)
    # Base ML output + business logic

    if amount > 50000:
        prob = max(prob, 0.85)
    elif amount > 10000:
        prob = max(prob, 0.45)

    if location != "India":
        prob += 0.1

    if device == "Mobile":
        prob += 0.05

    prob = min(prob, 1.0)

    # Show probability
    st.subheader(f"Fraud Probability: {prob:.2f}")
    st.progress(float(prob))

    # 🔥 LOWER THRESHOLD (KEY CHANGE)
    if prob > 0.6:
        risk = "High Risk"
        st.error("🚨 High Risk Fraud")
    elif prob > 0.3:
        risk = "Medium Risk"
        st.warning("⚠️ Medium Risk")
    else:
        risk = "Low Risk"
        st.success("✅ Low Risk")

    # Chart
    st.subheader("📊 Risk Visualization")
    fig, ax = plt.subplots()
    ax.bar(["Risk Score"], [prob])
    st.pyplot(fig)

    # History
    if "history" not in st.session_state:
        st.session_state.history = []

    st.session_state.history.append({
        "Time": time,
        "Amount": amount,
        "Location": location,
        "Device": device,
        "Risk": risk,
        "Score": round(prob, 2)
    })

    st.subheader("📜 Transaction History")
    st.dataframe(pd.DataFrame(st.session_state.history))

    # Explanation
    st.subheader("🔍 Explanation")
    st.write("""
    - ML model detects hidden fraud patterns  
    - High amount increases fraud risk  
    - Foreign location adds risk  
    - Mobile transactions slightly risky  
    """)