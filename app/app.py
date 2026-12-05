
import sys
from pathlib import Path

import streamlit as st
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from predict import load_artifacts, predict_article


st.set_page_config(
    page_title="AG News Classifier",
    page_icon="📰",
    layout="centered"
)


@st.cache_resource(show_spinner="Loading LSTM model...")
def load_model():
    return load_artifacts()


st.title("📰 AG News Classifier")
st.write("Classify news articles using a trained LSTM model.")

st.divider()


try:
    with st.spinner("Initializing classifier..."):
        model, vocabulary, config, special_tokens = load_model()

    st.success("LSTM model loaded successfully!")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


title = st.text_input(
    "Article Title",
    placeholder="Enter the article title..."
)

description = st.text_area(
    "Article Description",
    placeholder="Enter the article description...",
    height=180
)


if st.button("Classify Article", type="primary", use_container_width=True):

    if not title.strip() and not description.strip():
        st.warning("Please enter an article.")

    else:
        try:
            with st.spinner("Analyzing article..."):
                category, probabilities = predict_article(
                    title,
                    description,
                    model,
                    vocabulary,
                    config,
                    special_tokens
                )

            st.divider()

            st.subheader("Predicted Category")
            st.title(category)

            categories = [
                "World",
                "Sports",
                "Business",
                "Sci/Tech"
            ]

            results = pd.DataFrame({
                "Category": categories,
                "Probability": probabilities
            })

            results["Probability (%)"] = (
                results["Probability"] * 100
            )

            st.subheader("Category Probabilities")

            st.bar_chart(
                results,
                x="Category",
                y="Probability (%)"
            )

            st.dataframe(
                results[["Category", "Probability (%)"]].style.format(
                    {"Probability (%)": "{:.2f}%"}
                ),
                hide_index=True,
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")


st.divider()
st.caption("AG News Text Classification | LSTM | GloVe")
