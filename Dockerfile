# syntax=docker/dockerfile:1
# Credit risk assessment: Streamlit UI (default) or REST API (see docker-compose.yml).

# ---- builder: install the pinned dependencies into a virtualenv ----
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
COPY requirements.txt /tmp/requirements.txt
# The project itself is not installed: its source is copied to /app/src below.
RUN grep -v '^-e ' /tmp/requirements.txt > /tmp/requirements-runtime.txt \
    && /opt/venv/bin/pip install -r /tmp/requirements-runtime.txt

# ---- runtime: the virtualenv, the code and the model artifacts only ----
FROM python:3.12-slim AS runtime
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    CREDIT_DB_PATH=/data/credit_history.db \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
RUN useradd --create-home --uid 10001 appuser \
    && mkdir /data && chown appuser:appuser /data
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY src/ /app/src/
COPY app.py bank_logo.png /app/
COPY .streamlit/config.toml /app/.streamlit/config.toml
COPY artifacts/ /app/artifacts/
USER appuser
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
