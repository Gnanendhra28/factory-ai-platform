# ============================================================
# SmartFactory AI Platform
# Production Dockerfile
# ============================================================

FROM python:3.11-slim

# ------------------------------------------------------------
# Environment Variables
# ------------------------------------------------------------

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# ------------------------------------------------------------
# Working Directory
# ------------------------------------------------------------

WORKDIR /app

# ------------------------------------------------------------
# System Dependencies
# ------------------------------------------------------------

RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    g++ \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ------------------------------------------------------------
# Install Python Dependencies
# ------------------------------------------------------------

COPY requirements.txt .

RUN pip install --upgrade pip

RUN pip install -r requirements.txt

# ------------------------------------------------------------
# Copy Project
# ------------------------------------------------------------

COPY . .

# ------------------------------------------------------------
# Create Non-root User
# ------------------------------------------------------------

RUN useradd -ms /bin/bash appuser

RUN chown -R appuser:appuser /app

USER appuser

# ------------------------------------------------------------
# Expose API Port
# ------------------------------------------------------------

EXPOSE 8000

# ------------------------------------------------------------
# Health Check
# ------------------------------------------------------------

HEALTHCHECK --interval=30s \
            --timeout=10s \
            --start-period=20s \
            --retries=3 \
CMD curl -f http://localhost:8000/health || exit 1

# ------------------------------------------------------------
# Start Application
# ------------------------------------------------------------

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]