#!/usr/bin/env bash
set -euo pipefail

cd "${PROJECT_DIR:-/root/anime-recsys-cloud}"

mkdir -p log artifacts/checkpoints

export PYTHONUNBUFFERED=1
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
export EXPORT_TOP_K="${EXPORT_TOP_K:-500}"
export MULTIVAE_EPOCHS="${MULTIVAE_EPOCHS:-18}"
export BERT4REC_EPOCHS="${BERT4REC_EPOCHS:-12}"
export BERT4REC_MAX_USERS="${BERT4REC_MAX_USERS:-200000}"

gpu_csv="log/gpu_monitor.csv"
nvidia-smi \
  --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
  --format=csv \
  -l 30 > "${gpu_csv}" 2> log/gpu_monitor.stderr &
monitor_pid=$!
echo "${monitor_pid}" > log/gpu_monitor.pid

cleanup() {
  if kill -0 "${monitor_pid}" >/dev/null 2>&1; then
    kill "${monitor_pid}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

{
  echo "started_at=$(date -Is)"
  echo "project_dir=$(pwd)"
  echo "export_top_k=${EXPORT_TOP_K}"
  echo "multivae_epochs=${MULTIVAE_EPOCHS}"
  echo "bert4rec_epochs=${BERT4REC_EPOCHS}"
  echo "bert4rec_max_users=${BERT4REC_MAX_USERS}"
  nvidia-smi
} | tee log/run_header.log

source .venv/bin/activate

python scripts/train_neural_retrieval.py \
  --config configs/config.yaml \
  --multivae-only \
  --epochs "${MULTIVAE_EPOCHS}" \
  --export-top-k "${EXPORT_TOP_K}" \
  2>&1 | tee log/multivae_train.log

python scripts/train_neural_retrieval.py \
  --config configs/config.yaml \
  --bert4rec-only \
  --epochs "${BERT4REC_EPOCHS}" \
  --bert4rec-max-users "${BERT4REC_MAX_USERS}" \
  --export-top-k "${EXPORT_TOP_K}" \
  2>&1 | tee log/bert4rec_train.log

python - <<'PY'
from pathlib import Path

required = [
    Path("artifacts/checkpoints/multivae.pth"),
    Path("artifacts/checkpoints/bert4rec.pth"),
    Path("artifacts/multivae/score_matrix.npz"),
    Path("artifacts/multivae_online/online_multivae.npz"),
    Path("artifacts/bert4rec/score_matrix.npz"),
    Path("artifacts/multivae/metrics.pkl"),
    Path("artifacts/bert4rec/metrics.pkl"),
]

missing = [str(path) for path in required if not path.exists()]
for path in required:
    if path.exists():
        print(f"OK {path} {path.stat().st_size:,} bytes")

if missing:
    raise SystemExit("Missing artifacts: " + ", ".join(missing))
PY

echo "finished_at=$(date -Is)" | tee -a log/run_header.log
