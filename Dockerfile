# API:     docker build -t traffic-api .  &&  docker run --rm -p 8000:8000 traffic-api
# Stream:  docker compose up --build
FROM python:3.15-slim AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[api,stream]" && useradd --system --uid 10001 app

FROM base AS stream
COPY scripts/stream.py ./scripts/
COPY checkpoints/stream_delhi.pt ./checkpoints/
USER app
ENTRYPOINT ["python", "scripts/stream.py"]

FROM base AS api
COPY api.py ./
COPY checkpoints/api_bengaluru.pt checkpoints/api_delhi.pt ./checkpoints/
USER app
EXPOSE 8000
HEALTHCHECK --start-period=30s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=3)"]
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
