FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies from root requirements.txt
COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt

# Copy backend code and dataset folder
COPY backend/ ./backend/
COPY dataset/ ./dataset/

# Run from inside /app/backend so local imports (config, graph, rag) and chroma_db work
WORKDIR /app/backend


EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
