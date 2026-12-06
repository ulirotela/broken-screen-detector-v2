import io
import json
import time
from collections import deque
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import BackgroundTasks, FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from torchvision import models, transforms

from emailer import email_configured, send_alert

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

ALERT_LABELS = {"black", "broken"}   # these trigger an email
ALERT_MIN_CONFIDENCE = 0.6           # below this we do not email (model unsure)
MAX_EMAILS_PER_HOUR = 10             # protects your inbox if the public URL is shared
_sent_times: deque = deque()


def email_allowed() -> bool:
    now = time.time()
    while _sent_times and now - _sent_times[0] > 3600:
        _sent_times.popleft()
    if len(_sent_times) >= MAX_EMAILS_PER_HOUR:
        return False
    _sent_times.append(now)
    return True


app = FastAPI(title="Screen Detector v2")

classes = json.loads(Path("classes.json").read_text())  # ['black', 'broken', 'content']

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@app.post("/predict")
async def predict(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    send_email: bool = Form(True),
):
    image_bytes = await file.read()
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    input_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        probabilities = torch.softmax(model(input_tensor), dim=1)[0]

    confidence, index = torch.max(probabilities, 0)
    label = classes[index.item()]
    confidence = confidence.item()

    should_alert = (
        send_email
        and label in ALERT_LABELS
        and confidence >= ALERT_MIN_CONFIDENCE
        and email_configured()
        and email_allowed()
    )
    if should_alert:
        jpeg = io.BytesIO()
        image.save(jpeg, "JPEG", quality=85)
        background_tasks.add_task(send_alert, label, confidence, jpeg.getvalue())

    return {
        "label": label,
        "confidence": confidence,
        "probabilities": {c: probabilities[i].item() for i, c in enumerate(classes)},
        "alert_sent": should_alert,
    }


@app.get("/health")
def health():
    return {"status": "ok", "classes": classes, "email_configured": email_configured()}


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")
