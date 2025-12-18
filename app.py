import streamlit as st
import requests

st.set_page_config(page_title="Income AI", page_icon="🤖")
st.title("🤖 Income Prediction System")
st.write("This Frontend (Streamlit) sends data to the Backend (FastAPI) for inference.")

# User Inputs
st.sidebar.header("User Details")
age = st.sidebar.slider("Age", 18, 90, 30)
hours = st.sidebar.slider("Hours per Week", 1, 100, 40)

# Dropdowns
education = st.sidebar.selectbox("Education (Encoded)", [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])
gender = st.sidebar.selectbox("Gender (Encoded)", [0,1])
workclass = st.sidebar.selectbox("Workclass (Encoded)", [0,1,2,3,4,5,6,7,8])

if st.button("Get Prediction"):
    # Prepare data
    payload = {
        "age": age,
        "education": education,
        "gender": gender,
        "workclass": workclass,
        "hours_per_week": hours
    }
    
    # Send to FastAPI
    url = "http://fastapi-app:8000/predict"
    
    try:
        response = requests.post(url, json=payload, timeout=5)
        if response.status_code == 200:
            result = response.json()
            st.success(f"Prediction: {result['prediction']}")
            st.info(f"Confidence: {result['confidence']:.2f}")
        else:
            st.error(f"Error from API: {response.text}")
    except Exception as e:
        st.error(f"Could not connect to Backend. Error: {e}")