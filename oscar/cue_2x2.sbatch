#!/bin/bash
#SBATCH -J cue_2x2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#
# Attribute cue x relation cue (predictions fixed in notes/cue_2x2_predictions.md), N-shot:
#   1. src/cue_2x2.py       LTH naming by head kind, accuracy and error types in the 4 cells
#                           (heads and kinds: the N-shot classification, lth_classification_<N>shot_per_shot)
#   2. src/self_report_v2.py the self-report in the same 4 cells (frozen vocabulary; questions task, common)
# Tasks: next_item, prev_item, present-past, antonym (country-capital has no A- cell).
#   N_SHOT=10 sbatch oscar/cue_2x2.sbatch
# Output: output/Llama-3.2-1B-Instruct/across_tasks/cue_2x2/ and .../self_report_v2_cue/

set -euo pipefail
N_SHOT="${N_SHOT:?set N_SHOT, e.g. N_SHOT=10 sbatch oscar/cue_2x2.sbatch}"
mkdir -p logs
REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
module load python/3.11.11-5e66
source "$REPO_ROOT/.venv/bin/activate"

CLS="output/Llama-3.2-1B-Instruct/across_tasks/lth_classification_${N_SHOT}shot_per_shot/rates.csv"
[[ -f "$CLS" ]] || { echo "missing $CLS (run classify_lth.py --n_shot $N_SHOT --lth_list per_shot)"; exit 1; }

echo "=== src/cue_2x2.py $(date +%T)"
python src/cue_2x2.py --n_shot "$N_SHOT" --lth_list per_shot --n_prompts 100
echo "=== src/self_report_v2.py cue cells $(date +%T)"
python src/self_report_v2.py --n_shot "$N_SHOT" --tasks next_item prev_item present-past antonym \
    --conditions "cue_A+R+" "cue_A+R-" "cue_A-R+" "cue_A-R-" --tag cue --device cuda
echo "=== done $(date +%T)"
