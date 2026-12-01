#!/usr/bin/env bash
#SBATCH --job-name=formal-experiment
#SBATCH --array=0-11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
set -euo pipefail
# Pass the config path explicitly: Slurm executes a spool copy of this script.
CONFIG="$(realpath "${1:?experiment config path required}")"
PROJECT_ROOT="$(dirname "${CONFIG}")"
export PYTHONPATH="$(dirname "${PROJECT_ROOT}")${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON="${VENV_PATH:-${PROJECT_ROOT}/.venv}/bin/python"
if [[ "${2:-}" == "--reference-only" ]]; then
  if [[ "${SLURM_ARRAY_TASK_COUNT:-1}" != "1" ]]; then
    echo "reference preparation requires a single job: sbatch --array=0 ... --reference-only" >&2
    exit 2
  fi
  exec "${PYTHON}" -m formal_experiment.run_experiment --config "${CONFIG}" --reference-only
fi
exec "${PYTHON}" -m formal_experiment.run_experiment --config "${CONFIG}" --task "${SLURM_ARRAY_TASK_ID}"
