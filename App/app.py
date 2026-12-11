import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Project Files
BASE_DIR = Path(__file__).resolve().parent.parent

model = joblib.load(BASE_DIR / "Model" / "XGBoost.pkl")

cleaned_data = pd.read_csv(
    BASE_DIR / "Data" / "processed" / "eg_house_cleaned.csv"
)

X_train = pd.read_csv(
    BASE_DIR / "Data" / "processed" / "Train_Test_Split" / "X_train.csv"
)

feature_columns = X_train.columns.tolist()

# Page Configuration
st.set_page_config(
    page_title="Egypt House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 Egypt House Price Predictor")
st.write("Enter your property details to estimate its price.")

st.divider()

# Property Features
col1, col2 = st.columns(2)

with col1:
    property_type = st.selectbox(
        "Property Type",
        [
            'duplex', 'apartment', 'chalet',
            'standalone villa', 'twin house', 'town house'
        ]
    )

    bedrooms = st.number_input("Bedrooms", 1, 10, 3)
    bathrooms = st.number_input("Bathrooms", 1, 10, 2)
    area = st.number_input("Area (sqm)", 1, 2000, 150)

    level = st.selectbox(
        "Level",
        [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    )

with col2:
    furnished = st.selectbox("Furnished", ['No', 'Yes'])

    payment_option = st.selectbox(
        "Payment Option",
        ['Cash', 'Cash or Installment', 'Installment']
    )

    # Get City Columns
    base_features = [
        'Type', 'Bedrooms', 'Bathrooms', 'Area',
        'Furnished', 'Level', 'Payment_Option',
        'Area_Per_Bedroom', 'Bathrooms_Per_Bedroom',
        'Total_Rooms', 'Rooms_Per_100sqm',
        'Property_Size_Class'
    ]

    city_columns = [
        col for col in feature_columns
        if col not in base_features and col.lower() != 'other'
    ]

    city = st.selectbox("City", sorted(city_columns))

st.divider()

# Prediction
if st.button("Predict Price", use_container_width=True):

    # Feature Mappings
    type_mapping = {
        'apartment': 0,
        'duplex': 1,
        'chalet': 2,
        'twin house': 3,
        'town house': 4,
        'standalone villa': 5
    }

    payment_mapping = {
        'Cash': 0,
        'Installment': 1,
        'Cash or Installment': 2
    }

    # Create Input DataFrame
    input_data = pd.DataFrame(
        0.0,
        index=[0],
        columns=feature_columns
    )

    # Original Features
    input_data.loc[0, "Type"] = type_mapping[property_type]
    input_data.loc[0, "Bedrooms"] = bedrooms
    input_data.loc[0, "Bathrooms"] = bathrooms
    input_data.loc[0, "Area"] = area
    input_data.loc[0, "Furnished"] = 1 if furnished == "Yes" else 0
    input_data.loc[0, "Level"] = level
    input_data.loc[0, "Payment_Option"] = payment_mapping[payment_option]

    # Feature Engineering
    input_data.loc[0, "Area_Per_Bedroom"] = area / bedrooms

    input_data.loc[0, "Bathrooms_Per_Bedroom"] = (
        bathrooms / bedrooms
    )

    input_data.loc[0, "Total_Rooms"] = bedrooms + bathrooms

    input_data.loc[0, "Rooms_Per_100sqm"] = (
        (bedrooms + bathrooms) / area
    ) * 100

    # Property Size Class
    size_class = pd.cut(
        [area],
        bins=[0, 100, 150, 250, 400, np.inf],
        labels=[0, 1, 2, 3, 4]
    )[0]

    input_data.loc[0, "Property_Size_Class"] = int(size_class)

    # City One-Hot Encoding
    input_data.loc[0, city] = 1

    # Ensure Exact Feature Order
    input_data = input_data[feature_columns]

    # Prediction
    log_price = model.predict(input_data)

    predicted_price = np.exp(log_price[0])

    st.success("Estimated Property Price")
    st.subheader(f"{predicted_price:,.0f} EGP")