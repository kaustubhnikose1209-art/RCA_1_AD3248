
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="CarWise - Price Estimator",
    page_icon="🚙",
    layout="wide"
)

# Styling
st.markdown("""
<style>
.stApp {
    background-color: #f1f5f4;
}
[data-testid="stSidebar"] {
    background-color: #173b3a;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.header {
    background-color: #173b3a;
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}
.header h1 {
    color: white;
    font-size: 36px;
}
.header p {
    color: #d0e5df;
}
.result-box {
    background: #d9f3eb;
    border-left: 7px solid #159b78;
    padding: 30px;
    border-radius: 14px;
    margin-top: 20px;
}
.result-box h1 {
    color: #08785d;
    font-size: 38px;
}
div.stButton > button {
    background-color: #159b78;
    color: white;
    border-radius: 9px;
    width: 100%;
    height: 48px;
    border: none;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def train_model():
    df = pd.read_csv("CAR DETAILS FROM CAR DEKHO.csv")
    df = df.drop_duplicates()
    df = df.dropna(
        subset=["year", "km_driven", "selling_price"]
    )

    X = df[["year", "km_driven"]]
    y = df["selling_price"]

    model = LinearRegression()
    model.fit(X, y)

    return model

model = train_model()

# Sidebar
st.sidebar.title("🚙 CarWise")
st.sidebar.write("Vehicle Information")
st.sidebar.markdown("---")

year = st.sidebar.number_input(
    "Manufacturing Year",
    min_value=1990,
    max_value=2026,
    value=2015
)

km_driven = st.sidebar.number_input(
    "Kilometres Driven",
    min_value=0,
    value=50000,
    step=1000
)

predict = st.sidebar.button("Estimate Price")

# Main page
st.markdown("""
<div class="header">
    <h1>CarWise Price Estimator</h1>
    <p>Discover the estimated value of your used car.</p>
</div>
""", unsafe_allow_html=True)

st.subheader("Welcome to CarWise")
st.write(
    "Get an estimated resale value using machine learning. "
    "Enter your vehicle information in the sidebar."
)

# Information cards
col1, col2 = st.columns(2)

with col1:
    st.info("📅 Manufacturing Year\n\nEnter the year your car was manufactured.")

with col2:
    st.info("🛣️ Kilometres Driven\n\nEnter the total distance travelled.")

st.markdown("---")
st.subheader("Your Price Estimate")

if predict:
    input_data = pd.DataFrame({
        "year": [year],
        "km_driven": [km_driven]
    })

    prediction = model.predict(input_data)[0]

    st.markdown(
        f"""
        <div class="result-box">
            <p>Estimated Selling Price</p>
            <h1>₹ {prediction:,.2f}</h1>
            <p>Based on Multiple Linear Regression</p>
        </div>
        """,
        unsafe_allow_html=True
    )
else:
    st.write("Your estimated car price will appear here after prediction.")

st.markdown("---")
st.caption(
    "CarWise | Used Car Price Prediction | "
    "Multiple Linear Regression"
)
