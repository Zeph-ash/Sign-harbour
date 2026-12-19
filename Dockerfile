FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ISL_HOST=0.0.0.0 \
    ISL_PORT=7860 \
    ISL_CLOUD_MODE=True \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface

# System libraries required by OpenCV, MediaPipe, and runtime utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user as recommended for Hugging Face Spaces
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user:user . /app
RUN mkdir -p /app/data/logs /app/assets /home/user/.cache/huggingface && \
    chown -R user:user /app /home/user

USER user
EXPOSE 7860

CMD ["python", "main.py", "--no-browser", "--host", "0.0.0.0", "--port", "7860", "--allow-unauthenticated-network"]
