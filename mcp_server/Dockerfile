FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    TROPMOL_MODELS_DIR=/app/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

RUN tropmol download --module all \
    && mkdir -p /app/models \
    && cp /root/.cache/tropmol/v2.0/*.joblib /app/models/

RUN useradd -m -u 1000 user \
    && chown -R user:user /app
USER user

COPY --chown=user:user mcp_server.py .

EXPOSE 7860

CMD ["python", "mcp_server.py"]
