#!/bin/bash
#SBATCH -J route_tests
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#
# Route tests: how does a lexical task head (LTH) get its word?  (catch-up page, phase 5)
# Runs the five follow-up experiments for ONE shot count, on N-shot prompts with the N-shot LTH lists:
#
#   transplant     attention transplant (src/attention_transplant.py): swap a head's attention row, keep its values
#   path_ablation  Q/K/V path ablation (src/path_ablation.py): remove a sender group from one receiver input
#   binder         binder patching (src/binder_patching.py): pair-binding heads' output at the output slots
#   relay          relay mediation (src/relay_mediation.py): induction heads carrying the relation onward
#   slot_avg       slot averaging (src/slot_averaging.py): head output = average of output-slot values
#
# One experiment per job, so they run in parallel on separate GPUs:
#   for e in transplant path_ablation binder relay slot_avg; do N_SHOT=10 sbatch -J rt10_$e oscar/route_tests.sbatch $e; done
#   N_SHOT=20 sbatch -J rt20_binder oscar/route_tests.sbatch binder
#
# Environment:
#   N_SHOT          shots per prompt; the N-shot LTH lists must exist (run_pipeline.sbatch with N_SHOT, steps 1-3)
#   TASKS           tasks to consider (default: all 8); each experiment skips tasks it cannot run (see below)
#   EXTRA_RELATION  extra relation heads for binder/relay, e.g. "synonym=9,20" (a head read on another task)
#
# No head is hard-coded. Heads come from:
#   - the N-shot LTH lists                       (transplant, path_ablation receivers)
#   - the N-shot LTH classification, classify_lth.py; built here first if missing
#       binder/relay: every pair-dependent LTH of a task (kind "pair") is a relation head
#       slot_avg:     country-capital output-word LTH and antonym's strongest pair-dependent LTH
#   - the 5-shot sender labels, classify_senders.py (path_ablation sender groups, binder/relay binders and relays);
#     tasks without output/<model>/<task>/sender_classification/all_heads.csv are skipped
# Task-specific settings (not heads): park-country has 5-token inputs (--input_len 5 --random_demos);
# category tasks (country-capital, park-country) also get the animal-output target, where output slots and
# inputs decode to different words. Binder/relay prompts need 1-token inputs, so park-country is skipped there.
#
# Output folders carry _<N>shot; binder/relay add the relation head, e.g.
#   output/<model>/antonym/binder_patching_10shot/L8H31/

set -euo pipefail
mkdir -p logs
EXP="${1:?usage: N_SHOT=10 sbatch oscar/route_tests.sbatch transplant|path_ablation|binder|relay|slot_avg}"
N_SHOT="${N_SHOT:?set N_SHOT, e.g. N_SHOT=10}"
TASKS="${TASKS:-country-capital park-country present-past antonym synonym next_item prev_item capitalize}"
EXTRA_RELATION="${EXTRA_RELATION:-}"
MODEL="meta-llama/Llama-3.2-1B-Instruct"
MDIR="output/${MODEL##*/}"
CATEGORY_TASKS="country-capital park-country"

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
module load python/3.11.11-5e66
source "$REPO_ROOT/.venv/bin/activate"

SHOT=(--n_shot "$N_SHOT" --lth_list per_shot)
run() { echo "=== $* | $(date +%T)"; python "$@"; }
task_opts() { [[ "$1" == park-country ]] && echo "--input_len 5 --random_demos" || true; }
has_list() { [[ -f "$MDIR/$1/Heads/MAPS_nnsight/${N_SHOT}_shot_$1_heads_p0.1_k10.json" ]]; }
has_labels() { [[ -f "$MDIR/$1/sender_classification/all_heads.csv" ]]; }
is_category() { [[ " $CATEGORY_TASKS " == *" $1 "* ]]; }
pair_heads() {   # pair-dependent LTH of a task, as "L,H" words, strongest first
    python -c "import sys; sys.path.insert(0, 'src'); from route_utils import heads_of_kind
print(' '.join(f'{l},{h}' for l, h in heads_of_kind('output', '$MODEL', '$1', 'pair', $N_SHOT, 'per_shot')))"
}
ensure_classification() {
    if [[ ! -f "$MDIR/across_tasks/lth_classification_${N_SHOT}shot_per_shot/rates.csv" ]]; then
        run src/classify_lth.py "${SHOT[@]}"
    fi
}
relation_runs() {   # $1 = script; runs it for every (task, relation head)
    local script="$1" t h
    ensure_classification
    for t in $TASKS; do
        if [[ "$t" == park-country ]] || ! has_list "$t" || ! has_labels "$t"; then
            echo "--- skip $t (multi-token inputs, no $N_SHOT-shot list, or no sender labels)"; continue
        fi
        for h in $(pair_heads "$t"); do run "$script" --d_name "$t" --relation_head "$h" "${SHOT[@]}"; done
    done
    for spec in $EXTRA_RELATION; do
        run "$script" --d_name "${spec%%=*}" --relation_head "${spec#*=}" "${SHOT[@]}"
    done
}

echo "=== route tests: $EXP | N_SHOT=$N_SHOT | tasks: $TASKS"
case "$EXP" in
transplant)
    for t in $TASKS; do
        has_list "$t" || { echo "--- skip $t (no $N_SHOT-shot list)"; continue; }
        run src/attention_transplant.py --d_name "$t" $(task_opts "$t") "${SHOT[@]}" --device cuda
        if is_category "$t"; then
            run src/attention_transplant.py --d_name "$t" --target animal_outputs $(task_opts "$t") "${SHOT[@]}" --device cuda
        fi
    done
    ;;
path_ablation)
    for t in $TASKS; do
        if ! has_list "$t" || ! has_labels "$t"; then echo "--- skip $t (no $N_SHOT-shot list or no sender labels)"; continue; fi
        conds="clean"; is_category "$t" && conds="clean animal_outputs"
        run src/path_ablation.py --d_name "$t" --conditions $conds $(task_opts "$t") "${SHOT[@]}" --device cuda
    done
    ;;
binder) relation_runs src/binder_patching.py ;;
relay)  relation_runs src/relay_mediation.py ;;
slot_avg)
    ensure_classification
    run src/slot_averaging.py "${SHOT[@]}"
    ;;
*) echo "unknown experiment '$EXP'"; exit 1 ;;
esac
echo "=== all done | $(date +%T)"
