import streamlit as st

from src.app.train_page import render_train_page
from src.app.predict_page import render_predict_page


st.set_page_config(
    page_title="Customer Churn Intelligence",
    layout="wide",
)

st.title("Customer Churn Intelligence")

page = st.sidebar.radio(
    "Page",
    ["Train", "Predict"],
)

if page == "Train":
    render_train_page()
else:
    render_predict_page()