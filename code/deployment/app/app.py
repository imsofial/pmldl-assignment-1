import streamlit as st
import requests

st.title("ML Prediction App")

st.write("Input 4 features for prediction: ")
features = [st.number_input(f"Feature {i + 1}",value=0.0) for i in range(4)]

if st.button("Predict"):
    data = {"features": features}
    response = requests.post("http://api:8000/predict", json=data)

    if response.status_code==200:
        answer = response.json()
        st.success(f"Prediction: {answer['predictions']}")
        st.write(f"Probabilities: {answer['probabilities']}")
    else:
        st.error("API error")


