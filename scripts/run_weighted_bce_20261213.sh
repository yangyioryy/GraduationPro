#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-$ROOT/datasets/ptb-xl-1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3}"
PRIOR_PATH="${PRIOR_PATH:-$ROOT/runs/priors/ptbxl_clinicalbert.pt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/runs/weighted-bce-20261213}"
LOG_ROOT="${LOG_ROOT:-$ROOT/runs/weighted-bce-console-20261213}"
die() { echo "$*" >&2; exit 2; }
usage() { die "Usage: $0 [--dry-run] fresh NAME | [--dry-run] resume NAME CHECKPOINT"; }
dry_run=false
if [[ "${1:-}" == --dry-run ]]; then dry_run=true; shift; fi
[[ $# -ge 2 ]] || usage
mode="$1"; name="$2"; shift 2
[[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || die "Invalid output name"
out="$OUTPUT_ROOT/$name"
runtime=(--data-root "$DATA_ROOT" --output-dir "$out" --device cuda --num-workers "${NUM_WORKERS:-4}" --epochs 30 --log-every-steps 20 --checkpoint-every-steps 100)
case "$mode" in
  fresh)
    [[ $# -eq 0 ]] || usage
    [[ ! -e "$out" && ! -L "$out" ]] || die "Fresh output already exists; choose a new name"
    args=("${runtime[@]}" --preset paper --prior-path "$PRIOR_PATH" --loss bce --bce-positive-weight-power .5
      --base-dim 64 --fusion-dim 128 --attention-heads 8 --paper-revision 2 --prior-mode raw
      --fusion-gate-norm layernorm --dci-input-norm layernorm --fusion-value-norm layernorm
      --morphology-residual-scale 1 --backbone-dropout 0 --dci-mode full --fusion-stride 1 --kv-stride 1
      --optimizer adam --learning-rate 3e-4 --weight-decay 0 --batch-size 8 --seed 1234 --samples 5000
      --scheduler warmup_cosine --schedule-epochs 100 --warmup-epochs 3 --warmup-start-factor .01 --min-lr 1e-6
      --selection-metric macro_auc --early-stopping-patience 8 --early-stopping-min-delta .001)
    ;;
  resume)
    [[ $# -eq 1 ]] || usage
    checkpoint="$1"
    [[ -d "$out" && -f "$checkpoint" ]] || die "Resume requires existing output and checkpoint"
    # resolve() also follows checkpoint symlinks; reject paths pointing elsewhere.
    canonical_checkpoint="$("$PYTHON" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$checkpoint")"
    canonical_last="$("$PYTHON" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve()/"last.pt")' "$out")"
    [[ "$canonical_checkpoint" == "$canonical_last" ]] || die "Resume requires this output directory's last.pt"
    args=("${runtime[@]}" --checkpoint "$checkpoint")
    ;;
  *) usage ;;
esac
printf 'Command:'; printf ' %q' "$PYTHON" -u "$ROOT/train_interface.py" "${args[@]}"; printf '\n'
if "$dry_run"; then exit 0; fi
[[ -f "$DATA_ROOT/ptbxl_database.csv" && -f "$DATA_ROOT/scp_statements.csv" && -d "$DATA_ROOT/records500" ]] || die "DATA_ROOT requires metadata and records500"
if [[ "$mode" == fresh ]]; then
  [[ -f "$PRIOR_PATH" ]] || die "Fresh run requires an existing PRIOR_PATH"
fi
"$PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA preflight failed: install CUDA-enabled Torch and check GPU visibility")
x = torch.ones(8, device="cuda")
assert torch.isfinite((x @ x).cpu()), "Nonfinite CUDA operation"
torch.cuda.synchronize()
print("CUDA preflight:", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), flush=True)
PY
# Keep logs outside the output, even when roots are overridden.
"$PYTHON" -c 'import pathlib,sys; out,logs=map(lambda p:pathlib.Path(p).resolve(),sys.argv[1:]); assert out != logs and out not in logs.parents, "LOG_ROOT must be outside output"' "$out" "$LOG_ROOT"
mkdir -p -- "$LOG_ROOT"
log="$(mktemp "$LOG_ROOT/${name}-${mode}-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX.log")"
if [[ "$mode" == fresh ]]; then
  mkdir -p -- "$OUTPUT_ROOT"
  mkdir -- "$out"  # atomic no-overwrite guard, including concurrent launch
fi
echo "Console log: $log"
"$PYTHON" -u "$ROOT/train_interface.py" "${args[@]}" 2>&1 | tee "$log"
