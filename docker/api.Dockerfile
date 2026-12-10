# Online API image: FastAPI + the offline artifacts (mounted read-only, not baked in,
# so a retrain swaps models without rebuilding the image).
# CPU-only torch: inference for one profile is milliseconds, a GPU would idle.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
# dependencies first, against an empty package stub: a code change does not reinstall
# torch & co (the editable install points at /app/src, filled in by the next COPY)
RUN mkdir -p src/anime_recsys && touch src/anime_recsys/__init__.py \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -e ".[train,serve]"
COPY src ./src

COPY configs ./configs

EXPOSE 8000
# first start downloads the bge-m3 query encoder (~2.2 GB) into the hf-cache volume
HEALTHCHECK --interval=15s --timeout=5s --start-period=600s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "anime_recsys.serving.api:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000"]
