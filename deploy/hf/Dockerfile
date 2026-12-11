# Hugging Face Space (Docker SDK): the API and the built web UI in one container, CPU only.
# The code comes from GitHub, the trained artifacts from a HF model repo (deploy/hf/bundle.py),
# so this Space repo holds only this file and its README.
#
# Redis and ClickHouse are off here: no cache, no event log. The vibe agent works with
# a visitor's own key (X-LLM-* headers); the Space itself has no LLM key.

FROM node:22 AS src
ARG GIT_REPO=https://github.com/agandser/anime_recsys
ARG GIT_REF=main
RUN git clone --depth 1 --branch ${GIT_REF} ${GIT_REPO} /app
WORKDIR /app/frontend
# empty API base: the UI calls /health, /recommend, ... on its own origin
RUN npm ci && VITE_API_URL= npm run build

FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf \
    STATIC_DIR=/app/frontend/dist \
    BLAS_THREADS=2 \
    OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user
WORKDIR /app

COPY --from=src /app/pyproject.toml /app/README.md /app/LICENSE ./
COPY --from=src /app/src ./src
COPY --from=src /app/configs ./configs
COPY --from=src /app/frontend/dist ./frontend/dist
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install ".[train,serve]"

# ~1.4 GB of models + catalog, then the bge-m3 query encoder (~2.2 GB) baked into the image
ARG ARTIFACTS_REPO
RUN test -n "${ARTIFACTS_REPO}" \
    && hf download ${ARTIFACTS_REPO} --local-dir /app \
    && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')" \
    && rm -rf /app/.cache \
    && chown -R user /app
USER user

EXPOSE 7860
CMD ["uvicorn", "anime_recsys.serving.api:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "7860"]
