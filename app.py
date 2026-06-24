import streamlit as st
import joblib
import numpy as np

# Page Config
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# Load Files
model = joblib.load("house_price_model.pkl")
scaler = joblib.load("scaler.pkl")

# CSS
st.markdown("""
<style>

.stApp{
background: linear-gradient(
135deg,
#ff4ecd,
#7b68ee,
#00c6ff
);
}

.title{
text-align:center;
font-size:55px;
font-weight:bold;
color:white;
}

.subtitle{
text-align:center;
font-size:20px;
color:white;
}

.footer{
text-align:center;
color:white;
font-size:18px;
font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
"""
<div class='title'>
🏠 House Price Prediction
</div>
""",
unsafe_allow_html=True
)

st.markdown(
"""
<div class='subtitle'>
Machine Learning Based Real Estate Price Prediction
</div>
""",
unsafe_allow_html=True
)

st.markdown("---")

# Inputs
col1, col2 = st.columns(2)

with col1:

    sqft = st.number_input(
        "📏 Square Footage",
        min_value=500,
        value=2000
    )

    bedrooms = st.number_input(
        "🛏 Bedrooms",
        min_value=1,
        value=3
    )

    bathrooms = st.number_input(
        "🚿 Bathrooms",
        min_value=1,
        value=2
    )

    year_built = st.number_input(
        "🏡 Year Built",
        min_value=1900,
        value=2000
    )

with col2:

    lot_size = st.number_input(
        "🌳 Lot Size",
        min_value=1000,
        value=5000
    )

    garage = st.number_input(
        "🚗 Garage Size",
        min_value=0,
        value=2
    )

    neighborhood = st.slider(
        "⭐ Neighborhood Quality",
        1,
        10,
        5
    )

st.markdown("---")

if st.button("🔍 Predict House Price"):

    data = np.array([
        [
            sqft,
            bedrooms,
            bathrooms,
            year_built,
            lot_size,
            garage,
            neighborhood
        ]
    ])

    data = scaler.transform(data)

    prediction = model.predict(data)

    st.balloons()

    st.success(
        f"💰 Estimated House Price: ${prediction[0]:,.2f}"
    )

st.markdown("---")

st.markdown(
"""
<div class='footer'>
🚀 Developed by Basavaraj
</div>
""",
unsafe_allow_html=True
)