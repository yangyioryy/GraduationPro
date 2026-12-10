#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-$ROOT/datasets/ptb-xl-1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3}"
PRIOR_PATH="${PRIOR_PATH:-$ROOT/runs/priors/ptbxl_clinicalbert.pt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/runs/exp1220}"
DEVICE="${DEVICE:-cuda}"
die() { echo "$*" >&2; exit 2; }
usage() { die "Usage: $0 [--dry-run] {baseline|dropout|no-dci|dci|resume} NAME [CHECKPOINT for resume]"; }
dry_run=false
if [[ "${1:-}" == --dry-run ]]; then dry_run=true; shift; fi
[[ $# -ge 2 ]] || usage
mode="$1"; name="$2"; shift 2
[[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || die "Invalid output name"
out="$OUTPUT_ROOT/$name"
runtime=(--data-root "$DATA_ROOT" --output-dir "$out" --device "$DEVICE" --num-workers "${NUM_WORKERS:-4}" --log-every-steps 20 --checkpoint-every-steps 100)
if [[ "$mode" == resume ]]; then
  [[ $# -eq 1 ]] || usage
  checkpoint="$1"; shift
  [[ -d "$out" && -f "$checkpoint" ]] || die "Resume requires existing output directory and checkpoint"
  absolute_out="$(cd -- "$out" && pwd -P)"
  absolute_checkpoint="$(cd -- "$(dirname -- "$checkpoint")" && pwd -P)/$(basename -- "$checkpoint")"
  [[ "$absolute_checkpoint" == "$absolute_out/last.pt" ]] || die "Resume requires this output directory's last.pt"
  args=("${runtime[@]}" --checkpoint "$absolute_checkpoint")
else
  [[ $# -eq 0 ]] || usage
  [[ ! -e "$out" || -d "$out" ]] || die "Output exists and is not a directory"
  [[ ! -d "$out" || -z "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]] || die "Fresh output must be empty"
  common=("${runtime[@]}" --samples 5000 --seed 1234 --batch-size 8 --optimizer adam --learning-rate 0.0003 --weight-decay 0 --epochs 30 --scheduler warmup_cosine --schedule-epochs 100 --warmup-epochs 3 --warmup-start-factor 0.01 --min-lr 0.000001 --early-stopping-patience 8 --early-stopping-min-delta 0.001 --selection-metric macro_auc)
  case "$mode" in
    baseline) args=("${common[@]}" --model resnet1d18 --loss bce --base-dim 64);;
    dropout|no-dci|dci)
      [[ -f "$PRIOR_PATH" ]] || die "Missing real prior: $PRIOR_PATH"
      probability=0; dci_mode=bypass
      if [[ "$mode" == dropout ]]; then probability=0.2; dci_mode=full; fi
      args=("${common[@]}" --preset paper --prior-path "$PRIOR_PATH" --backbone-dropout "$probability" --dci-mode "$dci_mode" --loss paper --base-dim 64 --fusion-dim 128 --attention-heads 8 --paper-revision 2 --prior-mode raw --fusion-gate-norm layernorm --dci-input-norm layernorm --fusion-stride 1 --kv-stride 1 --label-smoothing .1 --tau 1 --gamma-pos 0 --gamma-neg 4);;
    *) usage;;
  esac
fi
command=("$PYTHON" "$ROOT/train_interface.py" "${args[@]}")
if "$dry_run"; then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
exec "${command[@]}"
