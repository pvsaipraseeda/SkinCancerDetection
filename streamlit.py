import requests
import streamlit as st
from PIL import Image

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Skin Prediction", page_icon="🩺", layout="centered")

st.title("🩺 Skin Condition Prediction")
st.caption("Upload a skin image and the model will predict the condition.")

with st.sidebar:
    st.header("About")
    st.write("CNN model trained on skin images (test accuracy ~82.6%).")
    st.warning("This is not a medical diagnosis. Please consult a dermatologist.")

uploaded = st.file_uploader("Upload a skin image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Predict", type="primary"):
        with st.spinner("Analyzing..."):
            try:
                files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
                res = requests.post(API_URL, files=files, timeout=60)
                res.raise_for_status()
                data = res.json()
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach the API. Is the FastAPI server running on port 8000?")
                st.stop()
            except Exception as e:
                st.error(f"Request failed: {e}")
                st.stop()

        st.subheader(f"Prediction: {data['prediction']}")
        st.metric("Confidence", f"{data['confidence'] * 100:.1f}%")

        st.write("**Class probabilities**")
        for label, prob in sorted(data["probabilities"].items(), key=lambda x: -x[1]):
            st.write(f"{label}: {prob * 100:.1f}%")
            st.progress(float(prob))

        if data["confidence"] < 0.6:
            st.info("Low confidence. Try a clearer, well-lit, close-up image.")

        st.caption(data["disclaimer"])