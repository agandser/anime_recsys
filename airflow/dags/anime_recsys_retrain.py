"""Weekly retraining of anime-recsys, end to end.

    AniList refresh -> catalog -> Spark ETL -> data checks -> ClickHouse load + reconcile
        -> candidate models (CPU in parallel, GPU through a 1-slot pool) + content
        -> CatBoost ranker -> quality gate -> promote -> hot-reload the API -> smoke test

Design choices worth defending:
  * Airflow orchestrates, it does not compute. Every step is a container from the
    project's own images (Spark image for ETL, CUDA image for training) started through
    the Docker API, so the DAG file only holds the graph, retries and resources.
  * Each step is an idempotent CLI of the `anime_recsys` package, keyed by the run id
    ({{ ds_nodash }}). Re-running a task overwrites its own outputs only; a failed run
    never touches production (the gate writes the pointer as the very last step).
  * GPU tasks share a pool with one slot: two trainings on one 8 GB card would OOM.
  * The gate compares against the current production run on full AND short profiles,
    so "better on average, worse for newcomers" does not ship.

The dataset is a static dump, so in this repo a run reproduces the same numbers; in a
live product the ETL would also read the `events` table the API writes to ClickHouse.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import requests
from airflow.decorators import dag, task
from airflow.providers.docker.operators.docker import DockerOperator
from docker.types import DeviceRequest, Mount

HOST_PROJECT = os.environ.get("HOST_PROJECT_DIR", "")  # absolute path on the Docker host
if not HOST_PROJECT:
    raise RuntimeError("set HOST_PROJECT_DIR (absolute project path) in .env for Airflow")
DOCKER_URL = os.environ.get("DOCKER_URL", "tcp://docker-proxy:2375")
NETWORK = os.environ.get("COMPOSE_NETWORK", "anime-recsys_default")
API_URL = os.environ.get("API_URL", "http://api:8000")
RUN_ID = "{{ ds_nodash }}"

MOUNTS = [
    Mount(source=f"{HOST_PROJECT}/data", target="/app/data", type="bind"),
    Mount(source=f"{HOST_PROJECT}/artifacts", target="/app/artifacts", type="bind"),
    Mount(source=f"{HOST_PROJECT}/configs", target="/app/configs", type="bind", read_only=True),
]
ENV = {"CLICKHOUSE_HOST": "clickhouse",
       "CLICKHOUSE_PASSWORD": os.environ.get("CLICKHOUSE_PASSWORD", "recsys")}


def step(task_id: str, command: str, image: str = "anime-recsys-train:latest",
         gpu: bool = False, **kwargs) -> DockerOperator:
    """One pipeline step = one container running one package CLI."""
    return DockerOperator(
        task_id=task_id,
        image=image,
        command=f"python -m {command}",
        docker_url=DOCKER_URL,
        network_mode=NETWORK,
        mounts=MOUNTS,
        environment=ENV,
        mount_tmp_dir=False,
        auto_remove="success",
        device_requests=[DeviceRequest(count=-1, capabilities=[["gpu"]])] if gpu else None,
        pool="gpu" if gpu else "default_pool",
        **kwargs,
    )


@dag(
    dag_id="anime_recsys_retrain",
    schedule="@weekly",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5), "owner": "recsys"},
    tags=["recsys", "training"],
    doc_md=__doc__,
)
def anime_recsys_retrain():
    etl_image = "anime-recsys-etl:latest"

    anilist = step("refresh_anilist", "anime_recsys.data.anilist", image=etl_image,
                   retries=3, retry_delay=timedelta(minutes=15))    # external API, rate limits
    catalog = step("build_catalog", "anime_recsys.data.catalog", image=etl_image)
    etl = step("spark_etl", "anime_recsys.data.etl", image=etl_image,
               execution_timeout=timedelta(hours=2))
    data_checks = step("data_checks", "anime_recsys.pipeline.data_checks", image=etl_image,
                       retries=0)
    load_ch = step("load_clickhouse", "anime_recsys.data.clickhouse_load", image=etl_image)
    reconcile = step("reconcile_clickhouse", "anime_recsys.pipeline.data_checks --clickhouse",
                     image=etl_image, retries=0)

    cpu_models = [step(f"train_{m}", f"anime_recsys.training.candidates --models {m} "
                                     f"--run-id {RUN_ID} --metrics-file metrics_{m}.json")
                  for m in ("popular", "als")]
    gpu_models = [step(f"train_{m}", f"anime_recsys.training.candidates --models {m} "
                                     f"--run-id {RUN_ID} --metrics-file metrics_{m}.json",
                       gpu=True, execution_timeout=timedelta(hours=6))
                  for m in ("ease", "multivae", "bert")]
    content = step("content_embeddings", f"anime_recsys.training.content --run-id {RUN_ID} "
                                          f"--metrics-file metrics_content.json", gpu=True)
    merge = step("merge_metrics", f"anime_recsys.training.candidates --merge-metrics "
                                  f"--run-id {RUN_ID}")
    ranker = step("train_ranker", f"anime_recsys.ranking.train --run-id {RUN_ID}", gpu=True,
                  execution_timeout=timedelta(hours=3))
    gate = step("quality_gate_and_promote",
                f"anime_recsys.pipeline.gate --run-id {RUN_ID} --promote", retries=0)

    @task(retries=3, retry_delay=timedelta(seconds=30))
    def reload_api(run_id: str) -> str:
        token = os.environ["ADMIN_TOKEN"]
        r = requests.post(f"{API_URL}/admin/reload", headers={"X-Admin-Token": token},
                          timeout=300)
        r.raise_for_status()
        version = r.json()["model_version"]
        if version != run_id:
            raise RuntimeError(f"API serves {version}, expected {run_id}")
        return version

    @task(retries=2, retry_delay=timedelta(seconds=30))
    def smoke_test(version: str) -> None:
        health = requests.get(f"{API_URL}/health", timeout=10).json()
        assert health["model_version"] == version and health["ranker"], health
        # Death Note and Monster (catalog ids, not MAL ids)
        body = {"ratings": [{"anime_id": 2, "rating": 10}, {"anime_id": 217, "rating": 9}],
                "k": 10}
        feed = requests.post(f"{API_URL}/recommend", json=body, timeout=30).json()
        assert len(feed["items"]) == 10, feed
        assert not {2, 217} & {it["anime_id"] for it in feed["items"]}, "seen titles leaked"

    anilist >> catalog >> etl >> data_checks >> load_ch >> reconcile
    data_checks >> cpu_models
    data_checks >> gpu_models
    data_checks >> content            # embeds the catalog, evaluates on the ETL splits
    [*cpu_models, *gpu_models, content] >> merge
    [merge, reconcile] >> ranker >> gate
    version = reload_api(RUN_ID)
    gate >> version
    smoke_test(version)


anime_recsys_retrain()
