import io
import base64
import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from torchvision import transforms
import cv2

from model_loader import load_model

app = FastAPI()

# ---------------- LOAD MODEL ----------------
MODEL_PATH = "model/convnext_tiny_best.pth"
model = load_model(MODEL_PATH)

class_names = ['4042', '4049']

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ---------------- PREDICT API ----------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image = Image.open(file.file).convert("RGB")
    img_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred = torch.argmax(probs, dim=1).item()

    return {
        "class": class_names[pred],
        "confidence": float(probs[0][pred])
    }