import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.datasets import load_wine

# Set page layout and title
st.set_page_config(page_title="Wine Classifier App", page_icon="🍷", layout="centered")

st.title("🍷 Wine Classification App")
st.write("""
### UAS Sistem Cerdas - Deployment Aplikasi
Aplikasi ini menggunakan model **Support Vector Classifier (SVC)** yang telah dioptimasi dengan pembobotan kelas (**Class Weighting**) untuk menangani data imbalance.
Masukkan karakteristik kimiawi anggur di panel sebelah kiri untuk memprediksi jenis kultivator.
""")

# Load datasets to get description and feature bounds
wine = load_wine()
feature_names = wine.feature_names
target_names = wine.target_names

# Load the trained pipeline
@st.cache_resource
def load_model():
    return joblib.load('wine_model_weighted.pkl')

model = load_model()

# Sidebar input fields dynamically generated
st.sidebar.header("Input Karakteristik Kimiawi Anggur")

# Creating sliders or number inputs based on typical bounds from datasets
def user_input_features():
    data = {}
    # Default standard values derived from minimum and maximum parameters of wine dataset
    defaults = {
        'alcohol': 13.0, 'malic_acid': 2.34, 'ash': 2.36, 'alcalinity_of_ash': 19.5,
        'magnesium': 99.7, 'total_phenols': 2.29, 'flavanoids': 2.03,
        'nonflavanoid_phenols': 0.36, 'proanthocyanins': 1.59, 'color_intensity': 5.1,
        'hue': 0.96, 'od280/od315_of_diluted_wines': 2.61, 'proline': 746.0
    }

    # Display inputs
    for feature in feature_names:
        # Clean feature name for display labels
        display_label = feature.replace('_', ' ').title()
        val = defaults.get(feature, 1.0)

        if feature == 'proline':
            data[feature] = st.sidebar.slider(display_label, 278.0, 1680.0, float(val))
        elif feature == 'magnesium':
            data[feature] = st.sidebar.slider(display_label, 70.0, 162.0, float(val))
        elif feature == 'alcalinity_of_ash':
            data[feature] = st.sidebar.slider(display_label, 10.6, 30.0, float(val))
        elif feature == 'color_intensity':
            data[feature] = st.sidebar.slider(display_label, 1.28, 13.0, float(val))
        else:
            data[feature] = st.sidebar.slider(display_label, 0.0, 15.0, float(val))

    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# Display the chosen input parameters
st.subheader("Karakteristik Anggur yang Dimasukkan")
st.write(input_df)

# Classification Prediction
if st.button("Prediksi Kelas Anggur"):
    prediction = model.predict(input_df.values)
    prediction_proba = model.decision_function(input_df.values) # distance to margin

    st.subheader("Hasil Prediksi")
    class_result = target_names[prediction[0]]
    st.success(f"Anggur ini diprediksi termasuk ke dalam: **{class_result.upper()}**")

    # Extra details
    st.write("""
    **Keterangan Kelas:**
    * **Class 0**: Kultivator Pertama
    * **Class 1**: Kultivator Kedua
    * **Class 2**: Kultivator Ketiga
    """)
