import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
from PIL import Image
from src.predict import predict_image

# ================= CONFIG =================
st.set_page_config(page_title="Fruit AI", layout="centered")

# ================= CUSTOM UI =================
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(to right, #f8f9fb, #eef2f7);
}

/* Title */
.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
}

/* Card */
.card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.05);
}

/* Buttons */
.stButton>button {
    background-color: #ff4b4b;
    color: white;
    border-radius: 8px;
    padding: 10px 20px;
    border: none;
}

/* Success */
.success-box {
    background: #e6ffed;
    padding: 15px;
    border-radius: 10px;
    text-align: center;
}

/* Confidence */
.conf-box {
    background: #f0f2f6;
    padding: 10px;
    border-radius: 10px;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)

# ================= HEADER =================
st.markdown('<div class="title">🍎 Fruit Classifier AI</div>', unsafe_allow_html=True)
st.write("")

# ================= CARD =================
st.markdown('<div class="card">', unsafe_allow_html=True)

# OPTION
option = st.radio("Choose Input Method", ["📁 Upload Image", "📸 Camera"])

img = None

# UPLOAD
if option == "📁 Upload Image":
    file = st.file_uploader("Upload fruit image", type=["jpg","png","jpeg"])
    if file:
        img = Image.open(file)

# CAMERA
elif option == "📸 Camera":
    cam = st.camera_input("Take a photo")
    if cam:
        img = Image.open(cam)

# DISPLAY IMAGE
if img:
    st.image(img, caption="Preview", width=300)

    if st.button("🔍 Predict"):
        label, conf = predict_image(img)

        st.markdown(f"""
        <div class="success-box">
            <h2>🍍 Prediction: {label}</h2>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="conf-box">
            Confidence: {conf*100:.2f}%
        </div>
        """, unsafe_allow_html=True)

        st.progress(float(conf))

st.markdown('</div>', unsafe_allow_html=True)

# ================= GRAPH =================
st.write("")
st.markdown("### 📊 Model Performance")

try:
    st.image("outputs/training_plot.png")
except:
    st.warning("Train model to see performance graph")