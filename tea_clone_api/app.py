import streamlit as st
import requests
from PIL import Image
import base64
import io
import cv2
import numpy as np

# ------------------ CONFIG ------------------
st.set_page_config(page_title="Tea Clone Identifier", layout="centered")

API_URL = "https://var34-tea-clone-api.hf.space/predict"

# ------------------ CSS ------------------
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #f4f6f5;
}

.block-container {
    padding-top: 1.5rem;
}

/* Header */
.header {
    background: linear-gradient(135deg, #1b5e20, #43a047);
    padding: 20px;
    border-radius: 16px;
    color: white;
    text-align: center;
    margin-bottom: 20px;
}

/* Card */
.card {
    background: white;
    padding: 18px;
    border-radius: 16px;
    box-shadow: 0px 6px 18px rgba(0,0,0,0.06);
    margin-top: 18px;
}

.card, .card * {
    color: #1a1a1a !important;
}

/* Titles */
.section-title {
    font-size: 16px;
    font-weight: 600;
    margin-bottom: 10px;
}

.big-text {
    font-size: 20px;
    font-weight: 600;
}

.confidence {
    font-size: 26px;
    font-weight: 700;
}

/* Button */
.stButton>button {
    background: linear-gradient(90deg, #2e7d32, #43a047);
    color: white;
    border-radius: 10px;
    height: 48px;
    font-size: 15px;
}

/* 🌈 Gradient Bar */
.gradient-bar {
    height: 12px;
    border-radius: 10px;
    background: linear-gradient(to right, blue, green, yellow, red);
    margin-top: 8px;
    margin-bottom: 5px;
}

/* Labels */
.legend-labels {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: #555;
}
</style>
""", unsafe_allow_html=True)

# ------------------ HEADER ------------------
st.markdown("""
<div class="header">
    <h2> Tea Clone Identifier456</h2>
    <p>AI-powered tea leaf classification</p>
</div>
""", unsafe_allow_html=True)

# ------------------ PREPROCESS FUNCTION ------------------
def preprocess_image(file_bytes):
    file_bytes = np.asarray(bytearray(file_bytes), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    # Resize
    image = cv2.resize(image, (224, 224))

    # HSV mask
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)

    # Leaf only
    leaf_only = cv2.bitwise_and(image, image, mask=mask)

    # Noise reduction
    leaf_only = cv2.medianBlur(leaf_only, 5)

    # CLAHE
    lab = cv2.cvtColor(leaf_only, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    leaf_only = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Convert back to bytes
    _, buffer = cv2.imencode(".jpg", leaf_only)
    return buffer.tobytes()

# ------------------ INPUT ------------------
col1, col2 = st.columns(2)

with col1:
    uploaded_file = st.file_uploader("Upload Photo", type=["jpg", "png", "jpeg"])

with col2:
    camera_file = st.camera_input("Take Photo")

file = uploaded_file if uploaded_file else camera_file

# ------------------ MAIN ------------------
if file:
    st.image(file, caption="Input Image", use_container_width=True)

    if st.button("🔍 Analyze Leaf"):

        with st.spinner("Analyzing leaf... 🌱"):

            processed_image = preprocess_image(file.getvalue())

            response = requests.post(
                API_URL,
                files={"file": processed_image}
            )

            result = response.json()

        if "error" in result:
            st.error(result["error"])

        else:
            clone = result["class"]
            confidence = float(result["confidence"])
            confidence_percent = confidence * 100

            # -------- RESULT --------
            st.markdown('<div class="card">', unsafe_allow_html=True)

            st.markdown('<div class="section-title">Prediction</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="big-text">🌱 {clone}</div>', unsafe_allow_html=True)

            st.markdown('<div class="section-title">Confidence</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="confidence">{confidence_percent:.2f}%</div>', unsafe_allow_html=True)

            st.progress(confidence)

            st.markdown('</div>', unsafe_allow_html=True)

            # -------- GRADCAM --------
            img_bytes = base64.b64decode(result["gradcam"])
            gradcam_img = Image.open(io.BytesIO(img_bytes))

            st.markdown('<div class="card">', unsafe_allow_html=True)

            st.markdown('<div class="section-title">Highlighted Leaf Areas</div>', unsafe_allow_html=True)
            st.caption("This image shows the parts of the leaf that helped the system make its prediction.")

            st.image(gradcam_img, use_container_width=True)

            # 🌈 Gradient Legend
            st.markdown('<div class="gradient-bar"></div>', unsafe_allow_html=True)
            st.markdown("""
            <div class="legend-labels">
                <span>Low</span>
                <span>High</span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('</div>', unsafe_allow_html=True)

            # -------- EXPLANATION --------
            st.markdown('<div class="card">', unsafe_allow_html=True)

            st.markdown('<div class="section-title">Explanation</div>', unsafe_allow_html=True)
            st.info("Detailed AI explanation will be added in the next version.")

            st.markdown('</div>', unsafe_allow_html=True)