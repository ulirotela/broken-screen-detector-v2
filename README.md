# Broken Screen Detector v2

Classifies a phone photo of a screen as **content**, **black** or **broken**, and emails an alert (with the photo) when the screen is black or broken. Includes a mobile web app: open it on a phone, take a photo, get the result.

Personal rebuild of a monitoring system I built at General Motors for 9 Cadillac Experience Centers (Cisco Meraki cameras, scheduled checks, 2 classes). This version is a small portable demo: on demand from a phone, 3 classes, no scheduler.

## Classes

| Class | Meaning | Email alert |
|-------|---------|-------------|
| `content` | Screen on, showing something | No |
| `black` | Screen off or black | Yes |
| `broken` | Cracked screen | Yes |

An alert is sent only if the confidence is 60% or more, with a limit of 10 emails per hour.

## How it works

1. `prepare_data.py` builds `data/dataset/{train,val}/{black,broken,content}` from: Roboflow cracked screens, a few Roboflow phones with content, a small sample of synthetic on/off screens (Hugging Face), and my own photos in `data/my_photos/negra` and `data/my_photos/contenido`. My photos are split in blocks of 3 consecutive images so near-duplicates never land in both train and test.
2. `train.py` fine-tunes ResNet18 (last block and a new head, the rest frozen with fixed BatchNorm), with augmentation and class weights. It reports accuracy on my own photos separately and saves the best model by that score.
3. `main.py` serves `POST /predict`, `GET /health` and the web app at `/`. `emailer.py` sends the alert through Resend (HTTPS API, used in the cloud) or Gmail SMTP (local).
4. `Dockerfile` packages it with CPU-only PyTorch. Deployed on Render's free tier.

```
Phone camera -> web page (resizes photo) -> POST /predict
   -> ResNet18 -> content / black / broken + probabilities
   -> black or broken (>= 60%) -> email with the photo
```

## Results (honest numbers)

| Metric | Value |
|--------|-------|
| Overall validation accuracy | about 94% (includes easy synthetic images) |
| My own held-out photos | 18 photos, between 78% and 100% depending on the run |
| Confusion matrix (best run) | black 28/28, broken 16/17, content 22/25 |

The test set of real photos is small, so treat this as a demo result, not a production number.

## Known limitations

- The `broken` class has no photos of my own: its images come only from Roboflow, so the model may partly recognise the photo style instead of the crack.
- Few phones and lighting conditions. Not tested on TVs or monitors.
- With too many synthetic images (300 per class) accuracy on real photos became unstable, so the sample is limited to 80 per class.

## Run it

```bash
uv sync
uv run python prepare_data.py
uv run python train.py            # writes model.pth and classes.json
cp .env.example .env              # add your email settings
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

Open `http://<your-computer-ip>:8000` on the phone (same Wi-Fi).

Email settings in `.env`: either `RESEND_API_KEY` + `ALERT_TO` (cloud) or `SMTP_USER` + `SMTP_PASSWORD` (Gmail app password) + `ALERT_TO`.

## Docker

```bash
docker build -t screen-detector .
docker run -p 8000:8000 --env-file .env screen-detector
```

## Next steps

- Real photos of cracked screens on different phones.
- Cross validation and a calibrated alert threshold.
- A rule like the GM one: alert only if the screen stays black across several photos.
