"""
Attribute cue x relation cue: which cue does each kind of lexical task head (LTH) read?

The query is fixed within a task; only the demos change (predictions: notes/cue_2x2_predictions.md).
    A+  attribute strong: demos from the query's own sub-domain (all months, all "-ed" verbs, all "un-" antonyms)
    A-  attribute weak:   demos from other sub-domains (letters and numbers for a month query, irregular verbs, ...)
    R+  relation intact:  each demo output is its own input's answer
    R-  relation broken:  the same demo outputs reassigned among the demos (seeded), so no demo keeps its own output
                          and none is paired with its own input (e.g. no "seven: seven"); words unchanged
Demos never contain the query's input or its answer. All items are single-token, so the four cells have the same
token length. Sub-domains (an item's sub-domain is decided by its input):
    next_item, prev_item  type and case: number words, letters (lower/upper), double letters (lower/upper),
                          months, Roman numerals (days are too few to be queries, but can be A- demos)
    present-past          regular (past = input + -ed/-d/-ied/doubled consonant) vs irregular; queries regular
    antonym               prefixed (output = un/in/im/il/ir/dis/non + input) vs no prefix relation; queries prefixed

Measured per prompt and cell:
    naming      each LTH's top-k decoded tokens contain a task term (as in lth_corruption.py), for the task's LTH
                and their kinds from the N-shot classification (classify_lth.py), plus --n_control random heads per
                LTH layer that are no task's LTH (kind "control"), read the same way
    accuracy    the model's top token is the query's answer
    errors      wrong answers that stay in the query's sub-domain, and wrong answers copied from a demo output
The self-report on the same cells: python src/self_report_v2.py --conditions cue_A+R+ cue_A+R- cue_A-R+ cue_A-R-

Usage:
    python src/cue_2x2.py --n_shot 10 --lth_list per_shot
Outputs: output/<model>/across_tasks/cue_2x2[_tag]/{per_head.csv, per_prompt.csv, summary.csv, crossover.csv,
         examples.json, run_info.json}
"""
import argparse
import json
import os
import random
import re

import numpy as np
import pandas as pd
import torch
from nnsight import LanguageModel

from lth_corruption import load_items, run_condition, term_ids, verbalization
from route_utils import lth_kinds, model_dir
from shared_utils.prompt_utils import build_chunk_labeled_prompts

torch.set_grad_enabled(False)

TASKS = ["next_item", "prev_item", "present-past", "antonym"]
CELLS = ["A+R+", "A+R-", "A-R+", "A-R-"]
MONTHS = "january february march april may june july august september october november december".split()
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
NUMBERS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
           "sixteen seventeen eighteen nineteen twenty").split()
PREFIXES = ("un", "in", "im", "il", "ir", "dis", "non")


def seq_domain(word: str) -> str:
    w = word.lower()
    case = "U" if word.isupper() else "l"
    if w in MONTHS:
        return "month"
    if w in DAYS:
        return "day"
    if w in NUMBERS:
        return "number"
    if re.fullmatch(r"[a-z]", w):
        return f"letter_{case}"
    if re.fullmatch(r"([a-z])\1", w):
        return f"double_{case}"
    if re.fullmatch(r"[ivxlc]+", w):
        return "roman"
    return "other"


def is_regular(i: str, o: str) -> bool:
    return o in (i + "ed", i + "d") or (i.endswith("y") and o == i[:-1] + "ied") or (len(i) > 2 and o == i + i[-1] + "ed")


def is_prefixed(i: str, o: str) -> bool:
    return any(o == p + i for p in PREFIXES)


def is_reverse_prefixed(i: str, o: str) -> bool:
    return any(i == p + o for p in PREFIXES)


def sub_domain(task: str, item: dict) -> str:
    i, o = item["input"], item["output"]
    if task in ("next_item", "prev_item"):
        return seq_domain(i)
    if task == "present-past":
        return "regular" if is_regular(i, o) else "irregular"
    if task == "antonym":
        return "prefixed" if is_prefixed(i, o) else ("reverse_prefixed" if is_reverse_prefixed(i, o) else "plain")
    raise ValueError(task)


QUERY_DOMAINS = {"present-past": {"regular"}, "antonym": {"prefixed"}}
WEAK_DOMAINS = {"present-past": {"irregular"}, "antonym": {"plain"}}   # A- demos for these tasks


def in_query_domain(task: str, query_dom: str, word: str) -> bool:
    """Is a predicted word in the query's sub-domain (a category-consistent answer)?"""
    w = word.strip()
    if task in ("next_item", "prev_item"):
        return seq_domain(w) == query_dom
    if task == "present-past":
        return w.endswith("ed") or w.endswith("d")
    if task == "antonym":
        return w.lower().startswith(PREFIXES)
    raise ValueError(task)


def cue_items(tok, task: str, n_prompts: int, seed: int, n_shot: int) -> dict:
    """{"queries": [dataset index], "domain": {q: sub-domain}, cell: {q: (items = demos + [query], answer)}}"""
    data = load_items(task, tok, 1)
    dom = [sub_domain(task, d) for d in data]
    allowed_q = QUERY_DOMAINS.get(task)
    weak = WEAK_DOMAINS.get(task)

    def pools(q):
        query = data[q]
        banned = {query["input"].lower(), query["output"].lower()}
        ok = [i for i in range(len(data)) if i != q and data[i]["input"].lower() not in banned
              and data[i]["output"].lower() not in banned]
        strong = [i for i in ok if dom[i] == dom[q]]
        base = dom[q].split("_")[0]   # letter_l and letter_U are the same type: neither is A- for the other
        weak_pool = [i for i in ok if (dom[i] in weak if weak else dom[i].split("_")[0] != base and dom[i] != "other")]
        return strong, weak_pool

    eligible = []
    for q in range(len(data)):
        if dom[q] in ("other", "day") or (allowed_q and dom[q] not in allowed_q):
            continue
        strong, weak_pool = pools(q)
        if len(strong) >= n_shot and len(weak_pool) >= n_shot:
            eligible.append(q)
    queries = sorted(random.Random(seed).sample(eligible, min(n_prompts, len(eligible))))
    out = {"queries": queries, "domain": {q: dom[q] for q in queries}, "n_items": len(data), "n_eligible": len(eligible)}
    for c in CELLS:
        out[c] = {}
    for q in queries:
        strong, weak_pool = pools(q)
        for a, pool in (("A+", strong), ("A-", weak_pool)):
            demos = [data[i] for i in random.Random(f"{seed}-{task}-{q}-{a}").sample(pool, n_shot)]
            rotated = derange(demos, random.Random(f"{seed}-{task}-{q}-{a}-shuffle"))
            out[f"{a}R+"][q] = (demos + [data[q]], data[q]["output"])
            out[f"{a}R-"][q] = (rotated + [data[q]], data[q]["output"])
    return out


def derange(demos: list[dict], rng: random.Random) -> list[dict]:
    """reassign the demo outputs so that no demo gets its own output or an output equal to its input"""
    outs = [d["output"] for d in demos]
    for _ in range(10000):
        perm = rng.sample(range(len(demos)), len(demos))
        if all(outs[p].lower() != d["output"].lower() and outs[p].lower() != d["input"].lower()
               for p, d in zip(perm, demos)):
            return [{"input": d["input"], "output": outs[p]} for p, d in zip(perm, demos)]
    raise RuntimeError("no valid reassignment of outputs")


def bootstrap(values: dict[str, np.ndarray], n: int, seed: int) -> tuple[float, float]:
    """95% interval of the mean over tasks, resampling prompts within each task. values: task -> per-prompt values"""
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        means.append(np.mean(np.concatenate([v[rng.integers(0, len(v), len(v))] for v in values.values()])))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    ap.add_argument("--n_shot", type=int, default=10)
    ap.add_argument("--lth_list", default="per_shot", help="LTH classification to read heads and kinds from")
    ap.add_argument("--n_prompts", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=10, help="top-k decoded tokens, as in LTH identification")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_control", type=int, default=3, help="random non-LTH heads per task-head layer, kind 'control'")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()

    kinds = lth_kinds(args.save_root, args.model_name, args.n_shot, args.lth_list)
    model = LanguageModel(args.model_name, device_map="auto" if torch.cuda.is_available() else "cpu",
                          dispatch=True, dtype=torch.float32, attn_implementation="eager")
    tok = model.tokenizer
    with open(os.path.join("datasets", "dataset_info", "task_relation_dict.json"), encoding="utf-8") as f:
        terms = json.load(f)

    head_rows, prompt_rows, examples, info = [], [], [], {}
    for task in args.tasks:
        k_task = kinds[kinds.task == task]
        heads = [tuple(int(x) for x in h[1:].split("H")) for h in k_task["head"]]
        kind_of = dict(zip(k_task["head"], k_task["kind"]))
        all_lth = set(kinds["head"])
        # matched controls: n_control random non-LTH heads in each task head's layer (a null for the report link)
        crng, n_heads = random.Random(f"{args.seed}-{task}-control"), model.config.num_attention_heads
        for l in sorted({l for l, _ in heads}):
            pool = [(l, h) for h in range(n_heads) if f"L{l}H{h}" not in all_lth]   # no task head of any task
            for c in crng.sample(pool, min(args.n_control, len(pool))):
                if f"L{c[0]}H{c[1]}" not in kind_of:
                    heads.append(c)
                    kind_of[f"L{c[0]}H{c[1]}"] = "control"
        target_ids = term_ids(model, terms[task])
        cells = cue_items(tok, task, args.n_prompts, args.seed, args.n_shot)
        info[task] = {"heads": kind_of, "n_items": cells["n_items"], "n_eligible_queries": cells["n_eligible"],
                      "n_queries": len(cells["queries"]), "query_domains": pd.Series(cells["domain"]).value_counts().to_dict()}
        print(f"\n{task}: {len(cells['queries'])} queries of {cells['n_eligible']} eligible; heads {kind_of}", flush=True)
        length = None
        for cell in CELLS:
            qs = cells["queries"]
            prompts = [build_chunk_labeled_prompts(cells[cell][q][0], tok, args.n_shot, [args.n_shot])[0] for q in qs]
            answers = [cells[cell][q][1] for q in qs]
            lengths = {len(p["input_ids"]) for p in prompts}
            assert len(lengths) == 1, f"{task} {cell}: prompts differ in length"
            length = length or lengths
            assert lengths == length, f"{task} {cell}: length differs from the other cells"
            print(f"  {cell}: {prompts[0]['prompt']!r} -> {answers[0]!r}", flush=True)
            examples.append({"task": task, "cell": cell, "prompt": prompts[0]["prompt"], "answer": answers[0]})
            ans_ids = torch.tensor([tok(" " + a, add_special_tokens=False)["input_ids"][0] for a in answers])
            for start in range(0, len(prompts), args.batch_size):
                batch = prompts[start:start + args.batch_size]
                outputs, _, logits = run_condition(model, torch.tensor([p["input_ids"] for p in batch]), heads)
                pred = logits.argmax(-1)
                for b in range(len(batch)):
                    q = qs[start + b]
                    word = tok.decode(int(pred[b])).strip()
                    demo_outs = {it["output"].lower() for it in cells[cell][q][0][:-1]}
                    ok = bool(pred[b] == ans_ids[start + b])
                    prompt_rows.append({"task": task, "cell": cell, "query": q, "domain": cells["domain"][q],
                                        "answer": answers[start + b], "pred": word, "correct": float(ok),
                                        "err_in_domain": np.nan if ok else float(in_query_domain(task, cells["domain"][q], word)),
                                        "err_copy_demo": np.nan if ok else float(word.lower() in demo_outs)})
                for head in heads:
                    match, score = verbalization(model, outputs[head], target_ids, args.k)
                    name = f"L{head[0]}H{head[1]}"
                    for b in range(len(batch)):
                        head_rows.append({"task": task, "cell": cell, "query": qs[start + b], "head": name,
                                          "kind": kind_of[name], "naming": match[b].item(), "score": score[b].item()})

    hd, pr = pd.DataFrame(head_rows), pd.DataFrame(prompt_rows)
    save_dir = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks", "cue_2x2" + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(save_dir, exist_ok=True)
    hd.to_csv(os.path.join(save_dir, "per_head.csv"), index=False)
    pr.to_csv(os.path.join(save_dir, "per_prompt.csv"), index=False)

    # summary: naming per head and cell; behaviour per task and cell
    naming = hd.pivot_table(index=["task", "head", "kind"], columns="cell", values="naming").reset_index()
    behav = pr.groupby(["task", "cell"]).agg(accuracy=("correct", "mean"), err_in_domain=("err_in_domain", "mean"),
                                              err_copy_demo=("err_copy_demo", "mean"), n=("query", "size")).reset_index()
    naming.to_csv(os.path.join(save_dir, "summary.csv"), index=False)
    behav.to_csv(os.path.join(save_dir, "summary_behaviour.csv"), index=False)

    # crossover: per (task, head, query) attribute and relation effects on naming, pooled per head kind
    w = hd.pivot_table(index=["task", "head", "kind", "query"], columns="cell", values="naming").reset_index()
    w["attribute"] = (w["A+R+"] + w["A+R-"] - w["A-R+"] - w["A-R-"]) / 2
    w["relation"] = (w["A+R+"] + w["A-R+"] - w["A+R-"] - w["A-R-"]) / 2
    rows = []
    for kind, g in w.groupby("kind"):
        per_task_query = g.groupby(["task", "query"])[["attribute", "relation"]].mean().reset_index()
        for eff in ["attribute", "relation", "attribute_minus_relation"]:
            v = (per_task_query["attribute"] - per_task_query["relation"]) if eff == "attribute_minus_relation" \
                else per_task_query[eff]
            by_task = {t: v[per_task_query.task == t].to_numpy() for t in per_task_query.task.unique()}
            lo, hi = bootstrap(by_task, args.n_boot, args.seed)
            rows.append({"kind": kind, "effect": eff, "mean": float(v.mean()), "ci_low": lo, "ci_high": hi,
                         "n_heads": g["head"].nunique(), "tasks": " ".join(sorted(by_task))})
    cross = pd.DataFrame(rows)
    cross.to_csv(os.path.join(save_dir, "crossover.csv"), index=False)
    json.dump(examples, open(os.path.join(save_dir, "examples.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    tag = "" if (args.n_shot == 5 and args.lth_list == "union") else f"_{args.n_shot}shot_{args.lth_list}"
    json.dump({"tasks": args.tasks, "cells": CELLS, "n_shot": args.n_shot, "lth_list": args.lth_list,
               "lth_classification": os.path.join(model_dir(args.save_root, args.model_name), "across_tasks",
                                                  f"lth_classification{tag}", "rates.csv"),
               "n_prompts": args.n_prompts, "seed": args.seed, "k": args.k, "per_task": info,
               "predictions": "notes/cue_2x2_predictions.md"},
              open(os.path.join(save_dir, "run_info.json"), "w"), indent=2)
    pd.set_option("display.width", 240)
    print("\n" + naming.round(2).to_string(index=False))
    print("\n" + behav.round(2).to_string(index=False))
    print("\n" + cross.round(2).to_string(index=False))
    print(f"\nsaved to {save_dir}")


if __name__ == "__main__":
    main()
