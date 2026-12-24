#!/usr/bin/env bash
set -euo pipefail








PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
ENV_NAME="${ENV_NAME:-retro_planner_env}"
GPU="${GPU:-0}"
ITERATIONS="${ITERATIONS:-10}"
MAX_DEPTH="${MAX_DEPTH:-10}"
EXPANSION_TOPK="${EXPANSION_TOPK:-20}"
DATABASE_TOPK="${DATABASE_TOPK:-20}"
CANDIDATE_BEAM="${CANDIDATE_BEAM:-40}"
REPAIR_MAX_TOPK="${REPAIR_MAX_TOPK:-100}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/results/tnnls_ablation}"
DATA_ROOT="${DATA_ROOT:-/root/1/enzretro/enzretro-master/my_data/PaRoutes_multistep_test}"
DATABASE_PATH="${DATABASE_PATH:-${PROJECT_ROOT}/data/runtime/enzyme_retro.db}"
USPTO_TARGETS="${USPTO_TARGETS:-/root/autodl-tmp/my_model/chemcrow-public/datasets/USPTO-all-remapped/USPTO-multistep-190.txt}"
USPTO_STOCK="${USPTO_STOCK:-${PROJECT_ROOT}/data/stocks/zinc_stock_2021_10_3_canonical_smiles_total_10312151_add_8546.csv}"

cd "${PROJECT_ROOT}"
mkdir -p "${OUT_ROOT}"

run_paroutes_free() {
  local name="$1"
  shift
  conda run --no-capture-output -n "${ENV_NAME}" python benchmarks/evaluate_paroutes_route_search.py \
    --datasets n1 n5 \
    --data-root "${DATA_ROOT}" \
    --output-dir "${OUT_ROOT}/paroutes_free/${name}" \
    --iterations "${ITERATIONS}" \
    --max-depth "${MAX_DEPTH}" \
    --expansion-topk "${EXPANSION_TOPK}" \
    --gpu "${GPU}" \
    --database-path "${DATABASE_PATH}" \
    --database-top-k "${DATABASE_TOPK}" \
    --candidate-beam-width "${CANDIDATE_BEAM}" \
    --repair-max-top-k "${REPAIR_MAX_TOPK}" \
    "$@"
}

run_uspto() {
  local name="$1"
  shift
  conda run --no-capture-output -n "${ENV_NAME}" python benchmarks/evaluate_uspto190_route_search.py \
    --targets "${USPTO_TARGETS}" \
    --stock "${USPTO_STOCK}" \
    --output-dir "${OUT_ROOT}/uspto190/${name}" \
    --iterations "${ITERATIONS}" \
    --max-depth "${MAX_DEPTH}" \
    --expansion-topk "${EXPANSION_TOPK}" \
    --gpu "${GPU}" \
    --database-path "${DATABASE_PATH}" \
    --database-top-k "${DATABASE_TOPK}" \
    --candidate-beam-width "${CANDIDATE_BEAM}" \
    --repair-max-top-k "${REPAIR_MAX_TOPK}" \
    "$@"
}

echo "[1/3] PaRoutes open-stock search ablations"

run_paroutes_free base

run_paroutes_free database --database
run_paroutes_free memory --memory
run_paroutes_free repair --local-repair-mode rule
run_paroutes_free database_memory --database --memory
run_paroutes_free database_repair --database --local-repair-mode rule
run_paroutes_free full --database --memory --local-repair-mode rule

run_paroutes_free full_no_value --database --memory --local-repair-mode rule --no-depth-value

echo "[2/3] PaRoutes strict candidate-hit protocol"



conda run --no-capture-output -n "${ENV_NAME}" python benchmarks/evaluate_paroutes_reference_ranking.py \
  --splits n1 n5 \
  --conditions db db_memory db_repair db_memory_repair \
  --data-root "${DATA_ROOT}" \
  --output-dir "${OUT_ROOT}/paroutes_strict_graph_template" \
  --database-path "${DATABASE_PATH}" \
  --database-top-k "${DATABASE_TOPK}" \
  --candidate-beam-width "${CANDIDATE_BEAM}" \
  --repair-max-top-k "${REPAIR_MAX_TOPK}" \
  --gpu "${GPU}"




conda run --no-capture-output -n "${ENV_NAME}" python benchmarks/evaluate_paroutes_reference_ranking.py \
  --splits n1 n5 \
  --conditions db_memory_repair \
  --improved \
  --data-root "${DATA_ROOT}" \
  --output-dir "${OUT_ROOT}/paroutes_strict_improved" \
  --database-path "${DATABASE_PATH}" \
  --database-top-k "${DATABASE_TOPK}" \
  --candidate-beam-width 50 \
  --repair-max-top-k 50 \
  --fusion-beam-width 50 \
  --sequence-beam-size 50 \
  --sequence-max-top-k 50 \
  --validation-mode basic \
  --sequence-request-timeout 600 \
  --gpu "${GPU}"

echo "[3/3] USPTO stock-closure ablations"
run_uspto base
run_uspto database --database
run_uspto memory --memory
run_uspto repair --local-repair-mode rule
run_uspto database_memory --database --memory
run_uspto database_repair --database --local-repair-mode rule
run_uspto full --database --memory --local-repair-mode rule
run_uspto full_no_value --database --memory --local-repair-mode rule --no-depth-value

echo "All ablations completed.  Run scripts/summarize_reference_ranker_ablation.py to build the table."
