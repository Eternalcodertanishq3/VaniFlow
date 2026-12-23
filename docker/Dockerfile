FROM python:3.12-slim

# Install ffmpeg for audio processing and Noto fonts for Indic subtitle burn-in
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Non-root user for security with writable data/output directories
RUN useradd -m -u 1000 vaaniflow \
    && mkdir -p /app/data /app/outputs \
    && chown -R vaaniflow:vaaniflow /app/data /app/outputs
USER vaaniflow

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
