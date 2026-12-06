FROM python:3.13-slim

WORKDIR /app

# CPU-only PyTorch (much smaller than the default build)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py emailer.py classes.json model.pth ./
COPY static ./static

# Render sets $PORT; default 8000 locally
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
