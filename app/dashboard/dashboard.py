import streamlit as st
import requests
import pandas as pd

API = "http://fraud-api:8000"

st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Financial Fraud Detection Dashboard")

customer_id = st.text_input(
    "Customer ID",
    "C0001"
)

if st.button("Predict"):

    customer = requests.get(
        f"{API}/customer/{customer_id}"
    ).json()

    prediction = requests.get(
        f"{API}/predict/{customer_id}"
    ).json()

    transactions = requests.get(
        f"{API}/transactions/{customer_id}"
    ).json()

    prediction = requests.get(
        f"{API}/predict/{customer_id}"
    ).json()

    transactions = requests.get(
        f"{API}/transactions/{customer_id}"
    ).json()

    if "error" in customer:
        st.error(customer["error"])
        st.stop()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Age",
        customer["age"]
    )

    col2.metric(
        "Country",
        customer["country"]
    )

    col3.metric(
        "Balance",
        f"${customer['balance']:,.0f}"
    )

    st.divider()

    col1, col2 = st.columns(2)

    col1.metric(
        "Risk Score",
        customer["risk_score"]
    )

    if prediction["prediction"] == "Fraud":
        col2.error("🚨 FRAUD DETECTED")
    else:
        col2.success("✅ NORMAL")

    st.subheader("Fraud Probability")

    probability = prediction["fraud_probability"]

    st.progress(probability)

    st.write(f"**{probability*100:.2f}%**")

    st.divider()

    st.subheader("Customer Information")

    st.json(customer)

    st.divider()

    st.subheader("Transactions")

    df = pd.DataFrame(
        transactions["transactions"]
    )

    st.dataframe(
        df,
        use_container_width=True
    )

    if "Amount" in df.columns:

        st.subheader("Transaction Amounts")

        chart = df[["Amount"]]

        st.bar_chart(chart)