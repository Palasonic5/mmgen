#!/usr/bin/env bash
# Submit any mmgen .sbatch script using a configurable parent directory (MMGEN_ROOT).
# Priority:
#   1. MMGEN_ROOT env var (e.g. MMGEN_ROOT=/scratch/qz2086 ./sbatch/submit.sh sbatch/template.sbatch)
#   2. ~/.config/mmgen/paths.sh (user-local, outside git)
#   3. Default: /scratch/${USER}
set -euo pipefail

[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"

if [[ $# -lt 1 ]]; then
  echo "Usage: [MMGEN_ROOT=/path/to/parent] $0 [sbatch-flags...] <script.sbatch> [script-args...]" >&2
  exit 1
fi

mkdir -p "${MMGEN_ROOT}/mmgen_runs/logs"

has_output=0
for arg in "$@"; do
  case "$arg" in
    -o|--output|--output=*) has_output=1 ;;
  esac
done

if [[ $has_output -eq 1 ]]; then
  exec sbatch --export=ALL,MMGEN_ROOT="$MMGEN_ROOT" "$@"
else
  exec sbatch --output="${MMGEN_ROOT}/mmgen_runs/logs/%x_%j.out" --export=ALL,MMGEN_ROOT="$MMGEN_ROOT" "$@"
fi
