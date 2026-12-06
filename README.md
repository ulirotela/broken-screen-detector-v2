# Screen Detector v2

Classifies a phone screen photo as **black**, **broken** or **content** (normal), and emails an alert when it is black or broken. Mobile web app included: open it on the phone, take a photo, get the result.

Inspired by a monitoring system built at General Motors (Samsung TVs / Cadillac Experience Centers).

## Classes

| Class | Meaning | Email |
|-------|---------|-------|
| `content` | Screen on, showing something | No |
| `black` | Screen off / black | Yes |
| `broken` | Cracked screen | Yes |

## Pipeline

1. `prepare_data.py` builds `data/dataset/{train,val}/{black,broken,content}` from: Roboflow cracked screens, Hugging Face synthetic on/off screens, and your own photos in `data/my_photos/negra` and `data/my_photos/contenido`.
2. `train.py` fine-tunes ResNet18 (last block + new head, augmentation, class weights) and reports accuracy on your real photos separately.
3. `main.py` serves `POST /predict` and the web app at `/`. `emailer.py` sends the alert through Gmail SMTP.

## Run

```bash
uv sync
uv run python prepare_data.py
uv run python train.py        # writes model.pth + classes.json
cp .env.example .env          # then fill in the Gmail app password
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

Open `http://<your-mac-ip>:8000` on the phone (same Wi-Fi).

## Known limitations

- Most of the "black" and "content" training images are synthetic; real photos are what make it work with a camera.
- Trained on phone screens; may not generalise to TVs or monitors.
- Portfolio demo, not production-hardened.
