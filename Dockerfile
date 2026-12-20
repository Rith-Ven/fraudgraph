FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .

# Install CPU-compatible PyTorch.
RUN python -m pip install --no-cache-dir \
    torch==2.9.1 \
    --index-url https://download.pytorch.org/whl/cpu

RUN python -m pip install --no-cache-dir \
    -r requirements.txt

COPY app/ app/
COPY scripts/ scripts/
COPY tests/ tests/
COPY dashboard.py .

RUN mkdir -p data artifacts

EXPOSE 8000 8501

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]