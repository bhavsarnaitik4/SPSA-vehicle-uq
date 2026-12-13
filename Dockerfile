FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GIT_PYTHON_REFRESH=quiet \
    MLFLOW_TRACKING_URI=sqlite:////tracking/mlflow.db

WORKDIR /app
COPY requirements-container.txt ./requirements-container.txt
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements-container.txt

COPY src ./src
COPY run_inference.py ./run_inference.py
RUN mkdir -p /tracking /input /output

ENTRYPOINT ["python", "run_inference.py"]
