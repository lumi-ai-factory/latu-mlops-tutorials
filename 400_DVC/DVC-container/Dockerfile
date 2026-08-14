FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "dvc[s3]==3.50.1" \
    "pathspec<1.0.0" \
    "boto3<1.36.0"