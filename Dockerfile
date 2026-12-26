# syntax=docker/dockerfile:1
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_TELEMETRY=true
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin appuser \
    && install -d -o appuser -g appuser /app/models /mlflow /mlartifacts
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip uninstall -y --root-user-action=ignore setuptools wheel pip
COPY params.yaml .
COPY src/ ./src/
COPY registry/ ./registry/
COPY app/ ./app/
# Last, so that a new commit does not invalidate the layers above.
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT}
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
