
import streamlit as st
import pandas as pd
import joblib
import re
import html
import os
from transformers import pipeline
import matplotlib.pyplot as plt
import numpy as np

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="SENTINEL AI",
    page_icon="🛡️",
    layout="wide"
)



# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_models():

    lr_model = joblib.load(
        "models/logistic_regression_model.pkl"
    )

    tfidf = joblib.load(
        "models/tfidf_vectorizer.pkl"
    )

    bert_classifier = pipeline(
        "text-classification",
        model="models/distilbert_disaster_classifier",
        tokenizer="models/distilbert_disaster_classifier",
        device=-1
    )

    return lr_model, tfidf, bert_classifier


# ---------------- TEXT CLEANING ----------------

def clean_text(text):

    text = html.unescape(str(text))
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_comparison():

    return pd.read_csv("outputs/model_comparison.csv")


# ---------------- DASHBOARD HEADER ----------------

st.title("🛡️ SENTINEL AI")

st.subheader(
    "Emergency Intelligence Dashboard"
)

st.caption(
    "AI-Based Emergency Message Classification System | "
    "Powered by NLP, Machine Learning and DistilBERT"
)

st.markdown(
    "An NLP-powered system for identifying "
    "disaster-related messages using machine learning."
)

st.divider()

# ---------------- MODEL METRICS ----------------

st.header("📊 Model Performance")

comparison = load_comparison()

st.dataframe(
    comparison.round(4),
    use_container_width=True,
    hide_index=True
)

st.subheader("Model Performance Comparison")

metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    x - width/2,
    comparison.iloc[0][metrics].values,
    width,
    label="Logistic Regression"
)

ax.bar(
    x + width/2,
    comparison.iloc[1][metrics].values,
    width,
    label="DistilBERT"
)

ax.set_ylabel("Performance Score")
ax.set_ylim(0, 1)
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
ax.set_title("Logistic Regression vs DistilBERT")
ax.grid(axis="y", alpha=0.3)

st.pyplot(fig)
plt.close(fig)

st.divider()

# ---------------- MESSAGE CLASSIFICATION ----------------

st.header("🚨 Emergency Message Analysis")

message = st.text_area(
    "Enter an emergency message:",
    placeholder="Example: A massive earthquake has damaged several buildings...",
    height=120
)

if st.button("🚨 Analyze Emergency Message", type="primary"):

    if not message.strip():

        st.warning("Please enter a message first.")

    else:

        with st.spinner("Loading models and analysing message..."):

            try:
                lr_model, tfidf, bert_classifier = load_models()

                cleaned = clean_text(message)

                # Logistic Regression
                vector = tfidf.transform([cleaned])
                lr_prediction = lr_model.predict(vector)[0]
                lr_confidence = lr_model.predict_proba(vector)[0][1] * 100

                lr_result = (
                    "Disaster-related"
                    if lr_prediction == 1
                    else "Non-disaster-related"
                )

                # DistilBERT
                bert_output = bert_classifier(cleaned)[0]

                bert_result = (
                    "Disaster-related"
                    if bert_output["label"] == "LABEL_1"
                    else "Non-disaster-related"
                )

                confidence = bert_output["score"] * 100

                st.success("Message analysis completed!")

                col1, col2 = st.columns(2)

                with col1:
                   st.subheader("Logistic Regression")
                   st.info(lr_result)
                   st.metric(
                        "Disaster-class probability",
                       f"{lr_confidence:.2f}%"
                  )

                with col2:
                    st.subheader("DistilBERT")
                    st.info(bert_result)
                    st.metric(
                        "DistilBERT model confidence",
                        f"{confidence:.2f}%"
                    )

                st.caption(
                    "Predictions indicate disaster relevance, "
                    "not emergency severity. This is an academic "
                    "demonstration and not an emergency response service."
                )

            except Exception as e:
                st.error(f"Model error: {e}")

st.divider()

# ---------------- ABOUT ----------------

st.header("About the Project")

st.write("""
SENTINEL AI uses Natural Language Processing to classify
text messages into disaster-related and non-disaster-related
categories.

**Technologies:** Python, Pandas, Scikit-learn, PyTorch,
Hugging Face Transformers and Streamlit.

**Models:** TF-IDF + Logistic Regression and DistilBERT.
""")

st.caption("SENTINEL AI | Minor Project Demonstration | 2026")
