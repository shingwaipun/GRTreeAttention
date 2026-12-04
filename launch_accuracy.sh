#!/usr/bin/env bash
set -euo pipefail

# TreeAttention SID accuracy launcher.
#
# Smoke test:
#   TASK_TYPE=ad GLOBAL_SAMPLE_SIZE=32 bash ./launch_accuracy.sh
#
# Full run:
#   TASK_TYPE=ad GLOBAL_SAMPLE_SIZE=0 bash ./launch_accuracy.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TASK_TYPE="${TASK_TYPE:-ad}"
NUM_SHARDS="${NUM_SHARDS:-4}"

# 0 means "all remaining samples from offset to end"
GLOBAL_SAMPLE_OFFSET="${GLOBAL_SAMPLE_OFFSET:-0}"
GLOBAL_SAMPLE_SIZE="${GLOBAL_SAMPLE_SIZE:-0}"

SAVE_EVERY="${SAVE_EVERY:-20}"
NUM_RETURN_SEQUENCES="${NUM_RETURN_SEQUENCES:-32}"
MAX_TOKENS="${MAX_TOKENS:-3}"
SID_RESTRICTED_DECODE="${SID_RESTRICTED_DECODE:-true}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-2048}"
BUCKET_LENGTHS="${BUCKET_LENGTHS:-512,1024,2048}"
TRUNCATION_SIDE="${TRUNCATION_SIDE:-left}"
APPEND_NO_THINK="${APPEND_NO_THINK:-true}"
DTYPE="${DTYPE:-auto}"

# Replace these placeholders with absolute paths to the model and benchmark data.
MODEL_PATH="${MODEL_PATH:-/absolute/path/to/model}"
DATA_DIR="${DATA_DIR:-/absolute/path/to/benchmark_data}"
SCRIPT="${SCRIPT:-${SCRIPT_DIR}/evaluate_sid.py}"
AGGREGATE_SCRIPT="${AGGREGATE_SCRIPT:-${SCRIPT_DIR}/aggregate_shards.py}"
AGGREGATE_OUTPUT_FILE="${AGGREGATE_OUTPUT_FILE:-global_aggregated_summary.json}"
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-./results_${TASK_TYPE}_4npu_treeattention_beam${NUM_RETURN_SEQUENCES}_tok${MAX_TOKENS}}"

mkdir -p "${BASE_OUTPUT_DIR}"

# logical 0/1/2/3 -> physical 2/3/4/5 in this environment.
# The Python process uses ASCEND_RT_VISIBLE_DEVICES="${card}".
LOGICAL_TO_PHYSICAL=(2 3 4 5)
ALL_LOGICAL=(0 1 2 3)

WAIT_AND_RETRY="${WAIT_AND_RETRY:-true}"
RETRY_INTERVAL="${RETRY_INTERVAL:-20}"

export PYTHONUNBUFFERED=1

cat <<EOF
[INFO] Script: ${SCRIPT}
[INFO] TASK_TYPE: ${TASK_TYPE}
[INFO] DATA_DIR: ${DATA_DIR}
[INFO] MODEL_PATH: ${MODEL_PATH}
[INFO] GLOBAL_SAMPLE_OFFSET: ${GLOBAL_SAMPLE_OFFSET}
[INFO] GLOBAL_SAMPLE_SIZE: ${GLOBAL_SAMPLE_SIZE}
[INFO] NUM_SHARDS: ${NUM_SHARDS}
[INFO] OUTPUT_DIR: ${BASE_OUTPUT_DIR}
[INFO] NUM_RETURN_SEQUENCES: ${NUM_RETURN_SEQUENCES}
[INFO] MAX_TOKENS: ${MAX_TOKENS}
[INFO] SID_RESTRICTED_DECODE: ${SID_RESTRICTED_DECODE}
[INFO] MAX_INPUT_LENGTH: ${MAX_INPUT_LENGTH}
[INFO] BUCKET_LENGTHS: ${BUCKET_LENGTHS}
[INFO] DTYPE: ${DTYPE}
EOF

get_total_samples() {
  python - "$DATA_DIR" "$TASK_TYPE" <<'PY'
import os
import sys
import pandas as pd

data_dir = sys.argv[1]
task = sys.argv[2]
path = os.path.join(data_dir, task, f"{task}_test.parquet")
df = pd.read_parquet(path)
print(len(df))
PY
}

calc_effective_run_size() {
  local total="$1"
  local offset="$2"
  local req_size="$3"

  if (( offset >= total )); then
    echo 0
    return
  fi

  local remain=$(( total - offset ))
  if (( req_size <= 0 )); then
    echo "${remain}"
  elif (( req_size > remain )); then
    echo "${remain}"
  else
    echo "${req_size}"
  fi
}

get_chunk_size() {
  local effective_size="$1"
  echo $(( (effective_size + NUM_SHARDS - 1) / NUM_SHARDS ))
}

get_shard_offset() {
  local shard_idx="$1"
  local chunk_size="$2"
  echo $(( GLOBAL_SAMPLE_OFFSET + shard_idx * chunk_size ))
}

get_shard_size() {
  local shard_idx="$1"
  local effective_size="$2"
  local chunk_size="$3"

  local local_start=$(( shard_idx * chunk_size ))
  if (( local_start >= effective_size )); then
    echo 0
    return
  fi

  local remain=$(( effective_size - local_start ))
  if (( remain > chunk_size )); then
    echo "${chunk_size}"
  else
    echo "${remain}"
  fi
}

get_model_name_dir() {
  basename "${MODEL_PATH%/}"
}

get_shard_outdir() {
  local shard_idx="$1"
  echo "${BASE_OUTPUT_DIR}/shard${shard_idx}"
}

get_shard_done_file() {
  local shard_idx="$1"
  local outdir
  outdir="$(get_shard_outdir "${shard_idx}")"
  local model_name
  model_name="$(get_model_name_dir)"
  echo "${outdir}/${model_name}/${TASK_TYPE}/test_generated.json"
}

is_shard_completed() {
  local shard_idx="$1"
  local done_file
  done_file="$(get_shard_done_file "${shard_idx}")"
  [[ -f "${done_file}" ]]
}

is_shard_running() {
  local shard_idx="$1"
  local chunk_size="$2"
  local shard_offset shard_size
  shard_offset="$(get_shard_offset "${shard_idx}" "${chunk_size}")"
  shard_size="$(get_shard_size "${shard_idx}" "${EFFECTIVE_RUN_SIZE}" "${chunk_size}")"

  if (( shard_size <= 0 )); then
    return 1
  fi

  pgrep -af "python ${SCRIPT}" | grep -q -- "--sample_offset ${shard_offset}.*--sample_size ${shard_size}\|--sample_size ${shard_size}.*--sample_offset ${shard_offset}"
}

get_busy_logical_devices() {
  local busy=()

  while read -r phys; do
    case "$phys" in
      2) busy+=(0) ;;
      3) busy+=(1) ;;
      4) busy+=(2) ;;
      5) busy+=(3) ;;
    esac
  done < <(
    npu-smi info | awk '
      /^\| [0-9]+[[:space:]]+[0-9]+[[:space:]]+\|/ {
        gsub(/^\|[[:space:]]*/, "", $0)
        split($0, a, "|")
        gsub(/[[:space:]]+/, "", a[1])
        print a[1]
      }
    ' | sort -u
  )

  printf '%s\n' "${busy[@]:-}" | awk 'NF' | sort -n | uniq
}

get_free_logical_devices() {
  mapfile -t BUSY_LOGICAL < <(get_busy_logical_devices)
  local free=()

  for dev in "${ALL_LOGICAL[@]}"; do
    local is_busy=0
    for b in "${BUSY_LOGICAL[@]:-}"; do
      if [[ "$dev" == "$b" ]]; then
        is_busy=1
        break
      fi
    done
    if [[ "$is_busy" -eq 0 ]]; then
      free+=("$dev")
    fi
  done

  printf '%s\n' "${free[@]:-}" | awk 'NF'
}

launch_one_shard() {
  local idx="$1"
  local card="$2"
  local chunk_size="$3"

  local shard_offset shard_size outdir logfile phys
  shard_offset="$(get_shard_offset "${idx}" "${chunk_size}")"
  shard_size="$(get_shard_size "${idx}" "${EFFECTIVE_RUN_SIZE}" "${chunk_size}")"

  if (( shard_size <= 0 )); then
    echo "[INFO] shard${idx} size=0, skip."
    return
  fi

  outdir="$(get_shard_outdir "${idx}")"
  logfile="${BASE_OUTPUT_DIR}/shard${idx}.log"
  phys="${LOGICAL_TO_PHYSICAL[$card]}"

  mkdir -p "${outdir}"

  echo "[INFO] Starting shard ${idx} on logical NPU ${card} (physical ${phys}), offset=${shard_offset}, size=${shard_size}"

  CMD=(
    python "${SCRIPT}"
    --model_path "${MODEL_PATH}"
    --data_dir "${DATA_DIR}"
    --task_types "${TASK_TYPE}"
    --sample_offset "${shard_offset}"
    --sample_size "${shard_size}"
    --save_every_n_samples "${SAVE_EVERY}"
    --num_return_sequences "${NUM_RETURN_SEQUENCES}"
    --max_tokens "${MAX_TOKENS}"
    --sid_restricted_decode "${SID_RESTRICTED_DECODE}"
    --batch_size "${BATCH_SIZE}"
    --dtype "${DTYPE}"
    --max_input_length "${MAX_INPUT_LENGTH}"
    --bucket_lengths "${BUCKET_LENGTHS}"
    --truncation_side "${TRUNCATION_SIDE}"
    --append_no_think "${APPEND_NO_THINK}"
    --output_dir "${outdir}"
  )

  ASCEND_RT_VISIBLE_DEVICES="${card}" "${CMD[@]}" > "${logfile}" 2>&1 &
  sleep 2
}

print_shard_status() {
  local chunk_size="$1"
  echo "[INFO] Shard status summary:"
  for idx in $(seq 0 $((NUM_SHARDS - 1))); do
    local shard_size
    shard_size="$(get_shard_size "${idx}" "${EFFECTIVE_RUN_SIZE}" "${chunk_size}")"
    if (( shard_size <= 0 )); then
      echo "  - shard${idx}: EMPTY"
    elif is_shard_completed "${idx}"; then
      echo "  - shard${idx}: COMPLETED"
    elif is_shard_running "${idx}" "${chunk_size}"; then
      echo "  - shard${idx}: RUNNING"
    else
      echo "  - shard${idx}: PENDING"
    fi
  done
}

all_shards_done_or_running() {
  local chunk_size="$1"
  for idx in $(seq 0 $((NUM_SHARDS - 1))); do
    local shard_size
    shard_size="$(get_shard_size "${idx}" "${EFFECTIVE_RUN_SIZE}" "${chunk_size}")"
    if (( shard_size <= 0 )); then
      continue
    fi
    if is_shard_completed "${idx}"; then
      continue
    fi
    if is_shard_running "${idx}" "${chunk_size}"; then
      continue
    fi
    return 1
  done
  return 0
}

all_shards_finished() {
  local chunk_size="$1"
  for idx in $(seq 0 $((NUM_SHARDS - 1))); do
    local shard_size
    shard_size="$(get_shard_size "${idx}" "${EFFECTIVE_RUN_SIZE}" "${chunk_size}")"
    if (( shard_size <= 0 )); then
      continue
    fi
    if ! is_shard_completed "${idx}"; then
      return 1
    fi
    if is_shard_running "${idx}" "${chunk_size}"; then
      return 1
    fi
  done
  return 0
}

TOTAL_SAMPLES="$(get_total_samples)"
EFFECTIVE_RUN_SIZE="$(calc_effective_run_size "${TOTAL_SAMPLES}" "${GLOBAL_SAMPLE_OFFSET}" "${GLOBAL_SAMPLE_SIZE}")"
CHUNK_SIZE="$(get_chunk_size "${EFFECTIVE_RUN_SIZE}")"

echo "[INFO] TOTAL_SAMPLES: ${TOTAL_SAMPLES}"
echo "[INFO] EFFECTIVE_RUN_SIZE: ${EFFECTIVE_RUN_SIZE}"
echo "[INFO] AUTO_CHUNK_SIZE: ${CHUNK_SIZE}"

if (( EFFECTIVE_RUN_SIZE <= 0 )); then
  echo "[ERROR] Nothing to run. Check GLOBAL_SAMPLE_OFFSET / GLOBAL_SAMPLE_SIZE."
  exit 1
fi

echo "[INFO] Planned shards:"
for idx in $(seq 0 $((NUM_SHARDS - 1))); do
  shard_offset="$(get_shard_offset "${idx}" "${CHUNK_SIZE}")"
  shard_size="$(get_shard_size "${idx}" "${EFFECTIVE_RUN_SIZE}" "${CHUNK_SIZE}")"
  echo "  shard${idx}: offset=${shard_offset}, size=${shard_size}"
done

while true; do
  mapfile -t FREE_LOGICAL < <(get_free_logical_devices)

  echo
  echo "[INFO] Free logical NPUs: ${FREE_LOGICAL[*]:-(none)}"
  print_shard_status "${CHUNK_SIZE}"

  SHARDS_TO_LAUNCH=()
  for idx in $(seq 0 $((NUM_SHARDS - 1))); do
    shard_size="$(get_shard_size "${idx}" "${EFFECTIVE_RUN_SIZE}" "${CHUNK_SIZE}")"
    if (( shard_size <= 0 )); then
      continue
    fi
    if is_shard_completed "${idx}"; then
      continue
    fi
    if is_shard_running "${idx}" "${CHUNK_SIZE}"; then
      continue
    fi
    SHARDS_TO_LAUNCH+=("${idx}")
  done

  echo "[INFO] Shards pending launch: ${SHARDS_TO_LAUNCH[*]:-(none)}"

  if all_shards_finished "${CHUNK_SIZE}"; then
    echo "[INFO] All shards have finished."
    break
  fi

  if [[ "${#SHARDS_TO_LAUNCH[@]}" -eq 0 ]]; then
    echo "[INFO] No pending shard needs launching right now."
  elif [[ "${#FREE_LOGICAL[@]}" -gt 0 ]]; then
    launch_count=$(( ${#FREE_LOGICAL[@]} < ${#SHARDS_TO_LAUNCH[@]} ? ${#FREE_LOGICAL[@]} : ${#SHARDS_TO_LAUNCH[@]} ))

    for ((i=0; i<launch_count; i++)); do
      launch_one_shard "${SHARDS_TO_LAUNCH[$i]}" "${FREE_LOGICAL[$i]}" "${CHUNK_SIZE}"
    done
  else
    echo "[INFO] No free NPUs right now."
  fi

  if all_shards_done_or_running "${CHUNK_SIZE}"; then
    echo "[INFO] All shards are now either COMPLETED or RUNNING."
    if [[ "${WAIT_AND_RETRY}" != "true" ]]; then
      break
    fi
  fi

  if [[ "${WAIT_AND_RETRY}" != "true" ]]; then
    echo "[INFO] WAIT_AND_RETRY=false, exit scheduler."
    break
  fi

  echo "[INFO] Waiting ${RETRY_INTERVAL}s before retry..."
  sleep "${RETRY_INTERVAL}"
done

echo
echo "[INFO] Final shard status:"
print_shard_status "${CHUNK_SIZE}"

if all_shards_finished "${CHUNK_SIZE}"; then
  echo "[INFO] Aggregating shard accuracy metrics."
  python "${AGGREGATE_SCRIPT}" \
    --base_dir "${BASE_OUTPUT_DIR}" \
    --output_file "${AGGREGATE_OUTPUT_FILE}"
else
  echo "[INFO] Not all shards have finished; skipping accuracy aggregation."
fi

echo "[INFO] Done."
echo "[INFO] Use: ps -ef | grep ${SCRIPT}"
echo "[INFO] Or:   tail -f ${BASE_OUTPUT_DIR}/shard0.log"
