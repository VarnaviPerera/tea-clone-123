import os
import streamlit as st
import requests
from PIL import Image
import base64
import io
import cv2
import numpy as np
from openai import AzureOpenAI

# ------------------ LOAD SECRETS ------------------
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
GPT_DEPLOYMENT_NAME = os.getenv("GPT_DEPLOYMENT_NAME")

client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT
)

# ------------------ CONFIG ------------------
st.set_page_config(page_title="Tea Clone Identifier", layout="centered")

API_URL = "https://var34-tea-clone-api.hf.space/predict"

# ------------------ GPT FUNCTION ------------------
def generate_explanation(original_bytes, gradcam_bytes, label, confidence):

    def encode(img_bytes):
        return base64.b64encode(img_bytes).decode("utf-8")

    original_b64 = encode(original_bytes)
    gradcam_b64 = encode(gradcam_bytes)

    response = client.chat.completions.create(
        model=GPT_DEPLOYMENT_NAME,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"""
You are an expert in Sri Lankan tea clone identification using leaf appearance and AI-based models.

You analyze tea clones 4042 and 4049 using:
- Original tea leaf image
- Grad-CAM heatmap showing model attention
- Prediction label and confidence score

You specialize in identifying subtle differences in leaf morphology such as:
- Leaf tip shape
- Leaf edge structure
- Vein patterns

---

MODEL CONTEXT (for internal reasoning only, DO NOT mention numbers in output):
A ConvNeXt model is used. It has learned subtle differences between clones based on leaf tip, edges, and vein patterns.

---

USER RESULT:
- Prediction: {label}
- Confidence: {confidence:.2f}%

---

TASK:
1. Observe the Grad-CAM heatmap and identify the main leaf regions influencing the prediction.
2. Explain in simple biological terms why this clone was predicted.
3. Mention only visible leaf features (tip, edge, vein).
4. Keep explanation extremely short and avoid repetition.
5. Do NOT mention any dataset, experiments, or numerical analysis.
6. Do NOT include model statistics or testing results.
7. Keep language simple and natural.

---

OUTPUT FORMAT (STRICT):

Paragraph (max 3–4 lines):
Explain why the model predicted this clone based on visible leaf features and Grad-CAM focus.

Final line (1 sentence):
Very short biological summary of the observation.

---

STYLE:
- Extremely concise
- Biological reasoning only
- No ML or dataset references
- No numbers or experiment discussion
- No repetition
"""
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{original_b64}"
                        }
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{gradcam_b64}"
                        }
                    }
                ]
            }
        ]
    )

    return response.choices[0].message.content


# ------------------ CSS ------------------
st.markdown("""
<style>
html, body {
    font-family: 'Inter', sans-serif;
    background-color: #f4f6f5;
}
.block-container { padding-top: 1.5rem; }

.header {
    background: linear-gradient(135deg, #1b5e20, #43a047);
    padding: 20px;
    border-radius: 16px;
    color: white;
    text-align: center;
    margin-bottom: 20px;
}

.card {
    background: white;
    padding: 18px;
    border-radius: 16px;
    box-shadow: 0px 6px 18px rgba(0,0,0,0.06);
    margin-top: 18px;
}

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

.stButton>button {
    background: linear-gradient(90deg, #2e7d32, #43a047);
    color: white;
    border-radius: 10px;
    height: 48px;
}

.gradient-bar {
    height: 12px;
    border-radius: 10px;
    background: linear-gradient(to right, blue, green, yellow, red);
}
</style>
""", unsafe_allow_html=True)

# ------------------ HEADER ------------------
st.markdown("""
<div class="header">
    <h2>Tea Clone Identifier</h2>
    <p>AI-powered tea leaf classification + explainable AI</p>
</div>
""", unsafe_allow_html=True)

# ------------------ PREPROCESS ------------------
def preprocess_image(file_bytes):
    file_bytes = np.asarray(bytearray(file_bytes), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    image = cv2.resize(image, (224, 224))

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)

    leaf = cv2.bitwise_and(image, image, mask=mask)
    leaf = cv2.medianBlur(leaf, 5)

    lab = cv2.cvtColor(leaf, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(2.0, (8,8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    leaf = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    _, buffer = cv2.imencode(".jpg", leaf)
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

        with st.spinner("Analyzing... 🌱"):

            processed = preprocess_image(file.getvalue())

            response = requests.post(
                API_URL,
                files={"file": processed}
            )

            result = response.json()

        if "error" in result:
            st.error(result["error"])
        else:
            label = result["class"]
            confidence = float(result["confidence"]) * 100

            st.markdown('<div class="card">', unsafe_allow_html=True)

            st.markdown("### Prediction")
            st.markdown(f"## 🌱 {label}")
            st.markdown(f"### Confidence: {confidence:.2f}%")

            st.progress(confidence / 100)

            st.markdown("</div>", unsafe_allow_html=True)

            # ---------------- GRADCAM ----------------
            gradcam_img = Image.open(io.BytesIO(base64.b64decode(result["gradcam"])))

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("### Grad-CAM Explanation")
            st.image(gradcam_img, use_container_width=True)
            st.markdown('<div class="gradient-bar"></div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # ---------------- GPT EXPLANATION ----------------
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("### AI Explanation")

            with st.spinner("Generating explanation... 🤖"):

                explanation = generate_explanation(
                    file.getvalue(),
                    base64.b64decode(result["gradcam"]),
                    label,
                    confidence
                )

            st.success(explanation)

            st.markdown("</div>", unsafe_allow_html=True)