FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    BABEL_HOST=0.0.0.0 \
    BABEL_PORT=8000 \
    BABEL_LOG_DIR=/app/runs

WORKDIR /app
COPY requirements_backend.txt ./requirements_backend.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements_backend.txt \
    && groupadd --system babel \
    && useradd --system --gid babel --create-home babel \
    && mkdir -p /app/runs \
    && chown -R babel:babel /app

COPY --chown=babel:babel backend ./backend
COPY --chown=babel:babel frontend ./frontend

USER babel
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health/ready', timeout=3)"

CMD ["python", "-m", "backend"]
