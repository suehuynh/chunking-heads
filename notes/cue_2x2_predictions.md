# Attribute cue x relation cue (cue 2x2): predictions, written before any result (2026-12-30)

Script: `src/cue_2x2.py` (heads, accuracy, errors) and `src/self_report_v2.py --conditions cue_A+R+ ...` (report).
Model Llama-3.2-1B-Instruct, 10 shots, seed 42. Heads and head kinds: the 10-shot classification
(`lth_classification_10shot_per_shot/rates.csv`). Self-report: frozen vocabulary, questions "task" and "common".

## Design
The query is fixed within a task; only the demos change.
- **A+ (attribute strong):** demos from the query's own sub-domain.
- **A− (attribute weak):** demos from other sub-domains.
- **R+:** pairs intact.
- **R−:** outputs rotated by one demo (no demo keeps its own output).

Demos never contain the query's input or its answer.

| task | sub-domain of the query (A+) | A− demos | head kinds available |
|---|---|---|---|
| next_item, prev_item | same type and case: number words, letters (lower/upper), double letters (lower/upper), months, Roman numerals | any other type | next_item: output-word (L12H3, L9H21); prev_item: pair (L11H29) |
| present-past | regular query; A+ = regular demos (visible "-ed") | irregular demos (still past tense: a weaker, not absent, cue) | pair (L9H15, L10H20, L6H24) |
| antonym | prefixed antonym (output = un/in/im/il/ir/dis/non + input); A+ = prefixed demos | antonyms with no prefix relation in either direction | pair (L8H31, L9H20, L10H16) + output-word (L9H21) |

Country-capital can't be used: there is no A− version that keeps the relation.

## Predictions (theory: output-word heads read attributes, pair heads read relations; the report reads attributes)
| measure | A+R+ | A+R− | A−R+ | A−R− |
|---|---|---|---|---|
| output-word heads, naming | high | high | low | low |
| pair heads, naming | high | low | high | low |
| accuracy | high | low | high | low |
| report (calibrated), if it reads attributes | high | high | low | low |

Errors in A+R− should mostly stay in the query's sub-domain (category-consistent errors).

## Bars
1. **Head crossover**, pooled per kind over tasks, effects on the naming rate:
   - attribute effect = mean(A+) − mean(A−);
   - relation effect = mean(R+) − mean(R−).

   Support if output-word heads have (attribute − relation) ≥ 0.2 **and** pair heads have (relation − attribute) ≥ 0.2, with both 95% bootstrap intervals (over prompts) above 0.
2. **Report:** support for "the report reads attributes" if, in A−R+, calibrated hit rate is ≥ 0.3 below A+R+ while accuracy is within 0.1 of A+R+. Tasks must have passed the v2 explicit check: next_item, present-past and antonym qualify; prev_item failed it, so it is reported but not counted.
3. **Errors:** support if ≥ 60% of the wrong answers in A+R− are in the query's sub-domain.

## Outcomes that count against it
- Both head kinds move with both cues.
- The report holds in A−R+.
- Accuracy falls in A−R+ (then that cell can't separate report from process).
