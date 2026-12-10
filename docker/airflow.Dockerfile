# Airflow only orchestrates: it needs the Docker provider, not the ML stack.
FROM apache/airflow:2.10.4-python3.11

RUN pip install --no-cache-dir "apache-airflow-providers-docker==3.14.*" requests
