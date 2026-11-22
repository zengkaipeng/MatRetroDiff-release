#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ "$#" -ne 1 ]]; then
  echo "Usage: DATA_DIR=/path/to/original/retro [OUTPUT_ROOT=runs/remove75] [NPROC_PER_NODE=4] bash $0 <seed>" >&2
  exit 2
fi

DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/dataset}"
DATA_DIR="$(cd "$DATA_DIR" && pwd)"
PROTOCOL_DIR="$PROJECT_ROOT/resources/splits/remove75/retro"

export DATA_DIR
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/runs/remove75}"
export SPLIT_CSV="${SPLIT_CSV:-$PROTOCOL_DIR/retro_split_zero_shot_remove75.csv}"
export PRECURSOR_ID_JSON="${PRECURSOR_ID_JSON:-$PROTOCOL_DIR/retro_precursor_id_zero_shot_remove75.json}"
export VAL_PRECURSOR_ID_JSON="${VAL_PRECURSOR_ID_JSON:-$DATA_DIR/retro_precursor_id.json}"
exec bash "$SCRIPT_DIR/train_two_stage.sh" retro element "$1"
