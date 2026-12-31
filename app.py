
import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

st.set_page_config(
    page_title="DriveSelect | Transmission Predictor",
    page_icon="🚘",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #f3f6fb;
    color: #172b4d;
}
.main-title {
    font-size: 40px;
    font-weight: 800;
    color: #173b70;
}
.subtitle {
    font-size: 16px;
    color: #63758c;
}
.panel {
    background-color: white;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #dce5f0;
    margin-bottom: 15px;
}
.result {
    background: linear-gradient(120deg, #1769aa, #3989d8);
    color: white;
    text-align: center;
    padding: 30px;
    border-radius: 16px;
}
.result h1, .result h2 {
    color: white;
}
div.stButton > button {
    background-color: #1769aa;
    color: white;
    border-radius: 10px;
    border: none;
    height: 48px;
    font-weight: bold;
    width: 100%;
}
div.stButton > button:hover {
    background-color: #0e4f86;
    color: white;
}
label {
    color: #173b70 !important;
}
</style>
""", unsafe_allow_html=True)

# Load and train model
@st.cache_resource
def train_model():
    df = pd.read_csv("CAR DETAILS FROM CAR DEKHO.csv")

    df = df.drop_duplicates()
    df = df.dropna(subset=["year", "km_driven", "transmission"])

    encoder = LabelEncoder()
    df["transmission_encoded"] = encoder.fit_transform(
        df["transmission"].astype(str)
    )

    X = df[["year", "km_driven"]]
    y = df["transmission_encoded"]

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    return model, encoder

model, encoder = train_model()

# Header
st.markdown(
    '<div class="main-title">🚘 DriveSelect</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Smart Vehicle Transmission Classifier</div>',
    unsafe_allow_html=True
)

st.write("")
st.markdown("---")

st.markdown("### Discover Your Vehicle Transmission")
st.write(
    "Enter the vehicle details to predict whether the "
    "transmission is Manual or Automatic."
)

# Layout
left, right = st.columns([1.2, 1])

with left:
    st.markdown(
        '<div class="panel"><h3>🚗 Vehicle Information</h3>'
        '<p>Provide the following details</p></div>',
        unsafe_allow_html=True
    )

    year = st.number_input(
        "Manufacturing Year",
        min_value=1990,
        max_value=2026,
        value=2015
    )

    km_driven = st.number_input(
        "Kilometres Driven",
        min_value=0,
        value=50000,
        step=1000
    )

    predict = st.button("Predict Transmission")

with right:
    st.markdown(
        '<div class="panel"><h3>📋 About Prediction</h3>'
        '<p>This machine learning model uses:</p>'
        '<ul><li>Manufacturing Year</li>'
        '<li>Kilometres Driven</li>'
        '<li>Logistic Regression</li></ul></div>',
        unsafe_allow_html=True
    )

    st.info(
        "The prediction is based on patterns learned "
        "from the training dataset."
    )

# Prediction
if predict:
    input_data = pd.DataFrame({
        "year": [year],
        "km_driven": [km_driven]
    })

    prediction = model.predict(input_data)[0]
    transmission = encoder.inverse_transform([prediction])[0]

    st.write("")
    st.markdown(
        f"""
        <div class="result">
            <h2>Predicted Transmission</h2>
            <h1>🚘 {transmission}</h1>
            <p>Machine Learning Prediction Result</p>
        </div>
        """,
        unsafe_allow_html=True
    )

st.write("")
st.markdown("---")
st.caption(
    "DriveSelect | Logistic Regression | "
    "Machine Learning Project"
)
