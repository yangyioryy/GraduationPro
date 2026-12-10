#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-$ROOT/datasets/ptb-xl-1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3}"
PRIOR_PATH="${PRIOR_PATH:-$ROOT/clinical_prior.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/runs/exp1220}"
usage() { echo "Usage: $0 {baseline|dropout|dci|resume} OUTPUT_NAME [CHECKPOINT for resume]"; }
[[ $# -ge 2 ]] || { usage >&2; exit 2; }
mode="$1"; name="$2"; shift 2
out="$OUTPUT_ROOT/$name"
common=(--data-root "$DATA_ROOT" --output-dir "$out" --samples 5000 --seed 1234 --batch-size 8 --optimizer adam --learning-rate 0.0003 --weight-decay 0 --epochs 30 --scheduler warmup_cosine --schedule-epochs 100 --warmup-epochs 3 --warmup-start-factor 0.01 --min-lr 0.000001 --early-stopping-patience 8 --early-stopping-min-delta 0.001 --selection-metric macro_auc)
case "$mode" in
 baseline) args=(--model resnet1d18 --loss bce);;
 dropout) [[ -f "$PRIOR_PATH" ]] || { echo "Missing prior: $PRIOR_PATH" >&2; exit 2; }; args=(--preset paper --prior-path "$PRIOR_PATH" --backbone-dropout 0.2 --dci-mode full --loss paper --base-dim 64 --fusion-dim 128 --attention-heads 8 --paper-revision 2 --prior-mode raw --fusion-gate-norm layernorm --dci-input-norm layernorm --fusion-stride 1 --kv-stride 1 --label-smoothing .1 --tau 1 --gamma-pos 0 --gamma-neg 4);;
 dci) [[ -f "$PRIOR_PATH" ]] || { echo "Missing prior: $PRIOR_PATH" >&2; exit 2; }; args=(--preset paper --prior-path "$PRIOR_PATH" --backbone-dropout 0 --dci-mode bypass --loss paper --base-dim 64 --fusion-dim 128 --attention-heads 8 --paper-revision 2 --prior-mode raw --fusion-gate-norm layernorm --dci-input-norm layernorm --fusion-stride 1 --kv-stride 1 --label-smoothing .1 --tau 1 --gamma-pos 0 --gamma-neg 4);;
 resume) [[ $# -eq 1 && -f "$1" ]] || { echo "Resume requires an existing checkpoint" >&2; exit 2; }; args=(--checkpoint "$1");;
 *) usage >&2; exit 2;;
esac
if [[ "$mode" != resume ]]; then
  [[ ! -e "$out" || -z "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]] || { echo "Fresh output must be empty: $out" >&2; exit 2; }
else
  [[ -d "$out" ]] || { echo "Resume output directory must exist: $out" >&2; exit 2; }
fi
exec "$PYTHON" "$ROOT/train_interface.py" "${common[@]}" "${args[@]}" "$@"
