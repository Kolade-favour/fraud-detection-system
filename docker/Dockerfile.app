
FROM python:3.11-slim

# Application working directory
WORKDIR /app

# Prevent Python from writing bytecode files
ENV PYTHONDONTWRITEBYTECODE=1

# Display application logs immediately
ENV PYTHONUNBUFFERED=1

# Install Python dependencies first
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY . .

# Make project modules importable
ENV PYTHONPATH=/app

# FastAPI and Streamlit ports
EXPOSE 8007 8501
