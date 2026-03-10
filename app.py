import streamlit as st
import joblib
import pandas as pd

# Page settings
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="centered"
)

st.markdown("""
<style>
.big-font {
    font-size:22px !important;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# Load model
data = joblib.load("fraud_model.pkl")
model = data["model"]
accuracy = data["accuracy"]

columns = [
'Time','V1','V2','V3','V4','V5','V6','V7','V8','V9','V10',
'V11','V12','V13','V14','V15','V16','V17','V18','V19','V20',
'V21','V22','V23','V24','V25','V26','V27','V28','Amount'
]

# Title
st.title("💳 Credit Card Fraud Detection")
st.markdown("Upload a **transaction file (.txt)** to check if it is fraudulent.")

st.divider()

# Show model accuracy
st.metric(label="Model Accuracy", value=f"{accuracy*100:.2f}%")

st.divider()

uploaded_file = st.file_uploader("Upload transaction TXT file", type=["txt"])

if uploaded_file:

    content = uploaded_file.read().decode("utf-8").strip().split("\n")

    rows = []
    for line in content:
        values = [float(x) for x in line.split()]
        rows.append(values)

    df = pd.DataFrame(rows, columns=columns)

    st.subheader("Uploaded Transactions")
    st.dataframe(df)

    predictions = model.predict(df)

    df["Prediction"] = predictions
    df["Prediction"] = df["Prediction"].map({0: "Legitimate", 1: "Fraud"})

    st.subheader("Prediction Results")
    st.dataframe(df)

    fraud_count = (predictions == 1).sum()
    legit_count = (predictions == 0).sum()

    col1, col2 = st.columns(2)

    col1.metric("Legitimate Transactions", legit_count)
    col2.metric("Fraudulent Transactions", fraud_count)

st.divider()
st.caption("Machine Learning Model: Logistic Regression")