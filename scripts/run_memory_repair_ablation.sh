#!/usr/bin/env bash
set -euo pipefail










PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
ENV_NAME="${ENV_NAME:-retro_planner_env}"
GPU="${GPU:-0}"
DATA_ROOT="${DATA_ROOT:-/root/1/enzretro/enzretro-master/my_data/PaRoutes_multistep_test}"
DATABASE_PATH="${DATABASE_PATH:-${PROJECT_ROOT}/data/runtime/enzyme_retro.db}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/results/improved_component_ablation_n1_n5}"

cd "${PROJECT_ROOT}"
mkdir -p "${OUTPUT_DIR}"

conda run --no-capture-output -n "${ENV_NAME}" python \
  benchmarks/evaluate_paroutes_reference_ranking.py \
  --splits n1 n5 \
  --conditions db db_memory db_repair db_memory_repair \
  --improved \
  --data-root "${DATA_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --database-path "${DATABASE_PATH}" \
  --database-top-k 20 \
  --candidate-beam-width 50 \
  --repair-max-top-k 50 \
  --repair-rank-scale 1.0 \
  --repair-retry-growth 1.5 \
  --repair-min-increment 2 \
  --repair-max-attempts 1 \
  --fusion-beam-width 50 \
  --sequence-augmentation 10 \
  --sequence-beam-size 50 \
  --sequence-max-top-k 50 \
  --sequence-request-timeout 600 \
  --validation-mode basic \
  --gpu "${GPU}"

echo "Completed. Results are under: ${OUTPUT_DIR}/{db,db_memory,db_repair,db_memory_repair}/{n1,n5}/"
