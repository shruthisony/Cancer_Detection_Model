import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras.models import load_model

# Load Model
model = load_model('cancer_detection_model.h5')

# classes
classes = ['Malignant','Benign']

# App Title
st.title("Cancer Detection Model")

# Input section - Modify fields for your requirements
st.subheader("Enter Features:")
mean_radius = st.number_input("mean radius")
mean_texture = st.number_input("mean texture")
mean_perimeter = st.number_input("mean perimeter")
mean_area = st.number_input("mean area")
mean_smoothness = st.number_input("mean smoothness")
mean_compactness = st.number_input("mean compactness")
mean_concavity = st.number_input("mean concavity")
mean_concave_points = st.number_input("mean concave points")
mean_symmetry = st.number_input("mean symmetry")
mean_fractal_dimension = st.number_input("mean fractal dimension")
radius_error = st.number_input("radius error")
texture_error = st.number_input("texture error")
perimeter_error = st.number_input("perimeter error")
area_error = st.number_input("area error")
smoothness_error = st.number_input("smoothness error")
compactness_error = st.number_input("compactness error")
concavity_error = st.number_input("concavity error")
concave_points_error = st.number_input("concave points error")
symmetry_error = st.number_input("symmetry error")
fractal_dimension_error = st.number_input("fractal dimension error")
worst_radius = st.number_input("worst radius")
worst_texture = st.number_input("worst texture")
worst_perimeter = st.number_input("worst perimeter")
worst_area = st.number_input("worst area")
worst_smoothness = st.number_input("worst smoothness")
worst_compactness = st.number_input("worst compactness")
worst_concavity = st.number_input("worst concavity")
worst_concave_points = st.number_input("worst concave points")
worst_symmetry = st.number_input("worst symmetry")
worst_fractal_dimension = st.number_input("worst fractal dimension")

# Add features to an array
input_features = np.array([[mean_radius, mean_texture, mean_perimeter, mean_area, mean_smoothness,
                            mean_compactness, mean_concavity, mean_concave_points, mean_symmetry, mean_fractal_dimension,
                            radius_error, texture_error, perimeter_error, area_error, smoothness_error, compactness_error,
                            concavity_error, concave_points_error, symmetry_error, fractal_dimension_error,
                            worst_radius, worst_texture, worst_perimeter, worst_area, worst_smoothness,
                            worst_compactness, worst_concavity, worst_concave_points, worst_symmetry, worst_fractal_dimension]])

if st.button("Predict"):
    prediction = model.predict(input_features)
    print('Predictions:',prediction)
    pred_label = [np.argmax(prediction)]
    print(pred_label[0])
    if pred_label[0] == 0:
        st.markdown('The breast cancer is Malignant')
    else:
        st.markdown('The breast cancer is Benign')
