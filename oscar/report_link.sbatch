#!/bin/bash
#SBATCH -J report_link
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#
# Report <-> heads, N-shot (predictions fixed in notes/report_link_predictions.md):
#   1. src/cue_2x2.py         the cue 2x2 again, 100 queries, with 3 random control heads per LTH layer (tag controls)
#   2. src/self_report_v2.py  the self-report on the same 100 queries in the 4 cells (tag cue100)
#   3. src/report_head_link.py per-prompt correlation of report and head naming, within cell, against the controls
#   4. src/report_ablation.py  causal: the report and the answer under mean-ablation of head groups, vs controls
#   N_SHOT=10 sbatch oscar/report_link.sbatch
# Output: output/Llama-3.2-1B-Instruct/across_tasks/{cue_2x2_controls, self_report_v2_cue100,
#         report_head_link_cue100, report_ablation}/

set -euo pipefail
N_SHOT="${N_SHOT:?set N_SHOT, e.g. N_SHOT=10 sbatch oscar/report_link.sbatch}"
mkdir -p logs
REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
module load python/3.11.11-5e66
source "$REPO_ROOT/.venv/bin/activate"

CLS="output/Llama-3.2-1B-Instruct/across_tasks/lth_classification_${N_SHOT}shot_per_shot/rates.csv"
[[ -f "$CLS" ]] || { echo "missing $CLS (run classify_lth.py --n_shot $N_SHOT --lth_list per_shot)"; exit 1; }
FREQ="output/Llama-3.2-1B-Instruct/across_tasks/Behavior/EP_top15_sender_frequency_${N_SHOT}shot.csv"
[[ -f "$FREQ" ]] || { echo "missing $FREQ (the N-shot path patching sharing step)"; exit 1; }

echo "=== src/cue_2x2.py with controls $(date +%T)"
python src/cue_2x2.py --n_shot "$N_SHOT" --lth_list per_shot --n_prompts 100 --n_control 3 --tag controls
echo "=== src/self_report_v2.py cue cells, 100 queries $(date +%T)"
python src/self_report_v2.py --n_shot "$N_SHOT" --tasks next_item prev_item present-past antonym --n_prompts 100 \
    --conditions "cue_A+R+" "cue_A+R-" "cue_A-R+" "cue_A-R-" --tag cue100 --device cuda
echo "=== src/report_head_link.py $(date +%T)"
python src/report_head_link.py --cue_tag controls --report_tag cue100
echo "=== src/report_ablation.py $(date +%T)"
python src/report_ablation.py --n_shot "$N_SHOT" --lth_list per_shot --n_prompts 50 --n_control 3 --device cuda
echo "=== done $(date +%T)"
