.PHONY: help demo up down etl-image etl catalog load-ch serve api web-dev images airflow test test-etl lint

help:
	@echo "demo       download the trained models (1.4 GB), run API + web UI, no training"
	@echo "up         start ClickHouse + Redis"
	@echo "etl        Spark ETL: raw ratings -> data/lake (in Docker)"
	@echo "catalog    AniList enrichment + clean taxonomy + franchise graph"
	@echo "load-ch    load lake + catalog into ClickHouse"
	@echo "serve      run the API locally with reload (http://localhost:8000/docs)"
	@echo "api        run API + web UI in Docker next to Redis + ClickHouse"
	@echo "web-dev    run the React UI with hot reload against a local API"
	@echo "images     build the Spark + CUDA job images the DAG runs"
	@echo "airflow    start Airflow (http://localhost:8080), DAG anime_recsys_retrain"
	@echo "test/lint  run pytest / ruff"
	@echo "test-etl   Spark ETL tests in the ETL image"

# trained serving artifacts from the Hugging Face Hub (deploy/hf/bundle.py uploads them)
DEMO_ARTIFACTS ?= Agandser/anime-recsys-artifacts

demo:
	pip install -q "huggingface_hub>=0.30"
	hf download $(DEMO_ARTIFACTS) --local-dir .
	$(MAKE) api

up:
	docker compose up -d clickhouse redis

down:
	docker compose down

etl-image:
	docker compose --profile jobs build etl

etl: etl-image
	docker compose run --rm etl python -m anime_recsys.data.etl

catalog:
	python -m anime_recsys.data.anilist
	python -m anime_recsys.data.catalog

load-ch: up
	docker compose run --rm etl python -m anime_recsys.data.clickhouse_load

serve:
	uvicorn anime_recsys.serving.api:create_app --factory --reload --port 8000

api:
	docker compose up -d --build api web     # UI: http://localhost:5173

web-dev:
	npm --prefix frontend run dev            # Vite on :5173, proxies /api to :8000

images:
	docker compose --profile jobs build etl train

airflow: images
	docker compose --profile airflow up -d --build

test:
	python -m pytest -q

test-etl:          ## Spark ETL tests inside the ETL image (needs Java)
	docker compose run --rm -v ./tests:/app/tests:ro etl \
		sh -c "pip install -q pytest && python -m pytest -q tests/test_etl.py"

lint:
	ruff check src tests airflow experiments deploy
