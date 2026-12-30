#!/bin/bash
#SBATCH -J sr_v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#
# Self-report v2 (src/self_report_v2.py), full run: 8 tasks, 50 prompts, 10-shot demos, chat + plain fill-in,
# 2 questions (task, common), 11 options x 3 frozen answer forms (datasets/dataset_info/self_report_vocab.json),
# calibration over 3 filler sets. Conditions:
#   clean            the report on normal demos
#   explicit         validity check: the task is stated before the demos; the report should be near ceiling
#   shuffled_pairs   pairs broken, words kept (does the report follow surface words or the computation?)
#   animal_outputs   outputs replaced by animals (does the report follow the output words?)
#   sbatch oscar/self_report_v2.sbatch
# Output: output/Llama-3.2-1B-Instruct/across_tasks/self_report_v2/

set -euo pipefail
mkdir -p logs
REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
module load python/3.11.11-5e66
source "$REPO_ROOT/.venv/bin/activate"

python src/self_report_v2.py --n_shot 10 --conditions clean explicit shuffled_pairs animal_outputs --device cuda
echo "=== done $(date +%T)"
