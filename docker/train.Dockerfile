# Training image: candidate models, content embeddings, ranker, quality gate.
# CUDA runtime base; the GPU is passed through by the orchestrator (DeviceRequest).
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
# deps against an empty package stub, code after: a code change keeps the pip layer
RUN mkdir -p src/anime_recsys && touch src/anime_recsys/__init__.py
# torch comes from the base image; everything else from the project extras
RUN pip install -e ".[train,serve]"
COPY src ./src

COPY configs ./configs
