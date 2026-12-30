#!/bin/bash
#SBATCH -J sr_v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#
# Self-report v2 (src/self_report_v2.py), all 8 tasks, 50 prompts, chat + plain fill-in, 3 phrasings, 3 null sets.
#   sbatch oscar/self_report_v2.sbatch                         clean + explicit (validity check)
#   sbatch -J sr_v2_cond oscar/self_report_v2.sbatch conditions  clean, explicit, shuffled_pairs, animal_outputs
# Output: output/Llama-3.2-1B-Instruct/across_tasks/self_report_v2[_conditions]/

set -euo pipefail
mkdir -p logs
MODE="${1:-check}"
REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
module load python/3.11.11-5e66
source "$REPO_ROOT/.venv/bin/activate"

if [[ "$MODE" == conditions ]]; then
    python src/self_report_v2.py --conditions clean explicit shuffled_pairs animal_outputs --tag conditions --device cuda
else
    python src/self_report_v2.py --conditions clean explicit --device cuda
fi
echo "=== done $(date +%T)"
