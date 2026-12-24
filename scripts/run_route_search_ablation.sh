#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-retro_planner_env}"
GPU="${GPU:-0}"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PAROUTES_ROOT="${PAROUTES_ROOT:-/root/1/enzretro/enzretro-master/my_data/PaRoutes_multistep_test}"
USPTO_GROUPS="${USPTO_GROUPS:-/root/autodl-tmp/my_model/chemcrow-public/datasets/USPTO-all-remapped/random500_groups}"
ZINC_STOCK="${ZINC_STOCK:-${PROJECT_ROOT}/data/stocks/zinc_stock_2021_10_3_canonical_smiles_total_10312151_add_8546.csv}"
DATABASE="${DATABASE:-${PROJECT_ROOT}/data/runtime/enzyme_retro.db}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/results/tnnls_open_search_ablation}"
RUN_USPTO="${RUN_USPTO:-0}"

cd "${PROJECT_ROOT}"
mkdir -p "${OUTPUT_ROOT}/inputs" "${OUTPUT_ROOT}/paroutes" "${OUTPUT_ROOT}/uspto"

python scripts/prepare_reference_replay_inputs.py \
  --paroutes-root "${PAROUTES_ROOT}" \
  --output-dir "${OUTPUT_ROOT}/inputs"

run_one() {
  local variant="$1"
  local targets="$2"
  local stock="$3"
  local out="$4"
  local memory_args=()
  local repair_args=()

  case "${variant}" in
    db)
      ;;
    db_memory)
      memory_args=(--memory --memory-path "${out}/memory.sqlite")
      ;;
    db_repair)
      repair_args=(--local-repair-mode rule --repair-max-top-k 50)
      ;;
    db_memory_repair)
      memory_args=(--memory --memory-path "${out}/memory.sqlite")
      repair_args=(--local-repair-mode rule --repair-max-top-k 50)
      ;;
    *)
      echo "unknown variant: ${variant}" >&2
      exit 2
      ;;
  esac

  mkdir -p "${out}"
  echo "START variant=${variant} targets=${targets}"
  conda run --no-capture-output -n "${ENV_NAME}" python benchmarks/evaluate_uspto190_route_search.py \
    --targets "${targets}" \
    --stock "${stock}" \
    --output-dir "${out}" \
    --iterations 50 \
    --max-depth 10 \
    --expansion-topk 10 \
    --gpu "${GPU}" \
    --database \
    --database-path "${DATABASE}" \
    --database-top-k 20 \
    --candidate-beam-width 10 \
    --max-candidate-queries 200 \
    --improved \
    --top1-safe-tie-epsilon 1e-6 \
    --fusion-beam-width 50 \
    --sequence-augmentation 10 \
    --sequence-beam-size 50 \
    --sequence-max-top-k 50 \
    --sequence-request-timeout 600 \
    --validation-mode basic \
    --keep-search \
    --fresh \
    "${memory_args[@]}" "${repair_args[@]}" \
    2>&1 | tee "${out}/run.log"
}

for split in n1 n5; do
  targets="${PAROUTES_ROOT}/${split}-targets.txt"
  stock="${OUTPUT_ROOT}/inputs/${split}-official-stock.csv"
  for variant in db db_memory db_repair db_memory_repair; do
    run_one "${variant}" "${targets}" "${stock}" "${OUTPUT_ROOT}/paroutes/${variant}/${split}"
  done
done

if [[ "${RUN_USPTO}" == "1" ]]; then
  for seed in $(seq 100 109); do
    targets="${USPTO_GROUPS}/USPTO-applications-random-500-products-seed${seed}.txt"
    for variant in db db_memory db_repair db_memory_repair; do
      run_one "${variant}" "${targets}" "${ZINC_STOCK}" "${OUTPUT_ROOT}/uspto/${variant}/seed${seed}"
    done
  done
fi

python scripts/summarize_route_search_ablation.py \
  --root "${OUTPUT_ROOT}" \
  --output "${OUTPUT_ROOT}/ablation_summary.json"
echo "Completed. Summary: ${OUTPUT_ROOT}/ablation_summary.json"
