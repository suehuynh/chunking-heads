"""
Cross-mapping: does the model follow the relation or the object match? (predictions: notes/cross_mapping_predictions.md)

Query Z (answer A = f(Z)), 9 filler demos and one critical demo at a fixed position; only the critical demo changes:
    CTRL    a same-sub-domain pair involving none of Z, A, P
    CM      P: Z   with f(P) = Z  (the query appears as an output; its partner P is the object-match answer)
    EXACT   Z: A   (manipulation check: the query with its own answer)
    PRESENT Q: P   with f(Q) = P  (next/prev only: P in context, same role as in CM, but not bound to Z); CM - PRESENT
                   separates the cross-mapping from copying any item that is present
Tasks: next_item, prev_item (P != A) and antonym (control: P = A, copying the partner helps).
Fillers: next/prev, 9 demos from other base sub-domains (cue_2x2.seq_domain); antonym, random pairs. None contains
Z, A or P. Queries and critical demos whose input has more than one output in the data are excluded.

Per prompt: the top answer, its category (correct / partner / echo / other) and log p(A) - log p(P).

Usage:
    python src/cross_mapping.py
Outputs: output/<model>/across_tasks/cross_mapping[_tag]/{per_prompt.csv, summary.csv, contrasts.csv, by_position.csv,
         examples.json, run_info.json}
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cue_2x2 import seq_domain  # noqa: E402
from route_utils import load_items, load_model, model_dir, pick_device  # noqa: E402
from shared_utils.prompt_utils import build_chunk_labeled_prompts  # noqa: E402

torch.set_grad_enabled(False)
CONDS = ["CTRL", "CM", "EXACT", "PRESENT"]


def build(tok, task: str, n_shot: int, n_max: int, seed: int) -> tuple[list[dict], dict]:
    data = load_items(task, tok, 1)
    outs = {}
    for x in data:
        outs.setdefault(x["input"], set()).add(x["output"])
    data = [x for x in data if len(outs[x["input"]]) == 1]          # unambiguous inputs only
    fwd = {x["input"]: x["output"] for x in data}
    inv = {}
    for x in data:
        inv.setdefault(x["output"], []).append(x["input"])
    seq = task in ("next_item", "prev_item")
    dom = {x["input"]: seq_domain(x["input"]) if seq else "all" for x in data}
    items = []
    for x in data:
        z, a = x["input"], x["output"]
        partners = [p for p in inv.get(z, []) if (p != a) == seq and (not seq or dom[p] == dom[z])]
        if not partners:
            continue
        items.append((z, a, sorted(partners)[0]))
    rng = random.Random(f"{seed}-{task}-queries")
    if len(items) > n_max:
        items = rng.sample(items, n_max)
    rows, skipped = [], 0
    for z, a, p in sorted(items):
        r = random.Random(f"{seed}-{task}-{z}")
        banned = {z, a, p}
        ok = [x for x in data if x["input"] not in banned and x["output"] not in banned]
        if seq:
            base = dom[z].split("_")[0]
            fill_pool = [x for x in ok if dom[x["input"]].split("_")[0] != base and dom[x["input"]] != "other"]
            ctrl_pool = [x for x in ok if dom[x["input"]] == dom[z]]
        else:
            fill_pool = ctrl_pool = ok
        if len(fill_pool) < n_shot - 1 or not ctrl_pool:
            skipped += 1
            continue
        fillers = r.sample(fill_pool, n_shot - 1)
        ctrl = r.choice(ctrl_pool)
        pos = r.randrange(n_shot)                                      # 0-based slot of the critical demo
        crit = {"CTRL": ctrl, "CM": {"input": p, "output": z}, "EXACT": {"input": z, "output": a}}
        if seq:
            qs = [q for q in inv.get(p, []) if q not in banned and dom[q] == dom[z]]
            if not qs:
                skipped += 1
                continue
            crit["PRESENT"] = {"input": sorted(qs)[0], "output": p}
        for c in [c for c in CONDS if c in crit]:
            demos = fillers[:pos] + [crit[c]] + fillers[pos:]
            rows.append({"task": task, "cond": c, "query": z, "answer": a, "partner": p, "pos": pos + 1,
                         "domain": dom[z], "items": demos + [{"input": z, "output": a}]})
    return rows, {"n_eligible": len(items), "n_skipped": skipped}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=["next_item", "prev_item", "antonym"])
    ap.add_argument("--n_shot", type=int, default=10)
    ap.add_argument("--n_max", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--build_only", action="store_true", help="build and check the prompts, no model run")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_name)
    rows, info = [], {}
    for t in args.tasks:
        r, i = build(tok, t, args.n_shot, args.n_max, args.seed)
        rows += r
        info[t] = i
    for r in rows:
        r["prompt"] = build_chunk_labeled_prompts(r["items"], tok, args.n_shot, [args.n_shot])[0]
    # checks: one token per answer form, same length across conditions of a query, no Z/A/P in fillers
    enc = lambda w: tok(" " + w, add_special_tokens=False)["input_ids"]
    for r in rows:
        for k in ("answer", "partner", "query"):
            assert len(enc(r[k])) == 1, (r[k], enc(r[k]))
    df = pd.DataFrame(rows)
    lens = df.assign(n=df.prompt.map(lambda p: len(p["input_ids"]))).groupby(["task", "query"]).n.nunique()
    info["prompts_with_unequal_length_across_conditions"] = int((lens > 1).sum())
    for t in args.tasks:
        info[t]["n_queries"] = int(df[df.task == t]["query"].nunique())
        info[t]["domains"] = df[(df.task == t) & (df.cond == "CM")].domain.value_counts().to_dict()
    print(json.dumps(info, indent=1))
    ex = df.groupby(["task", "cond"]).head(1)
    for _, r in ex.iterrows():
        print(r.task, r.cond, "pos", r.pos, "|", " ".join(f"{i['input']}:{i['output']}" for i in r["items"][:-1]), "|",
              r["query"], "->", r.answer, "(partner", r.partner + ")")
    if args.build_only:
        return

    dev = pick_device(args.device)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=getattr(torch, args.dtype),
                                                 attn_implementation="eager").to(dev).eval()
    out = []
    for _, r in df.iterrows():
        ids = torch.tensor([r.prompt["input_ids"]], device=dev)
        lp = torch.log_softmax(model(ids).logits[0, -1].float(), -1)
        top = int(lp.argmax())
        a, p, z = enc(r.answer)[0], enc(r.partner)[0], enc(r["query"])[0]
        cat = "correct" if top == a else "partner" if top == p else "echo" if top == z else "other"
        out.append({"task": r.task, "cond": r.cond, "query": r["query"], "answer": r.answer, "partner": r.partner,
                    "pos": r.pos, "domain": r.domain, "pred": tok.decode([top]).strip(), "category": cat,
                    "correct": float(top == a), "partner_ans": float(top == p and p != a),
                    "logp_answer": float(lp[a]), "logp_partner": float(lp[p]), "logit_diff": float(lp[a] - lp[p])})
    res = pd.DataFrame(out)
    save = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks",
                        "cross_mapping" + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(save, exist_ok=True)
    res.to_csv(os.path.join(save, "per_prompt.csv"), index=False)
    summ = res.groupby(["task", "cond"]).agg(accuracy=("correct", "mean"), partner=("partner_ans", "mean"),
                                             echo=("category", lambda c: (c == "echo").mean()),
                                             logit_diff=("logit_diff", "mean"), n=("query", "size")).reset_index()
    summ.to_csv(os.path.join(save, "summary.csv"), index=False)

    rng = np.random.default_rng(args.seed)
    con = []
    for t, d in res.groupby("task"):
        for m in ["correct", "partner_ans", "logit_diff"]:
            w = d.pivot_table(index="query", columns="cond", values=m).dropna()
            for c in [c for c in ["CM", "EXACT", "PRESENT"] if c in w.columns]:
                x = (w[c] - w["CTRL"]).to_numpy()
                bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(args.n_boot)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                con.append({"task": t, "measure": m, "contrast": f"{c} - CTRL", "estimate": x.mean(), "ci_low": lo,
                            "ci_high": hi, "n": len(x)})
            if "PRESENT" in w.columns:
                x = (w["CM"] - w["PRESENT"]).to_numpy()
                bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(args.n_boot)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                con.append({"task": t, "measure": m, "contrast": "CM - PRESENT", "estimate": x.mean(), "ci_low": lo,
                            "ci_high": hi, "n": len(x)})
    con = pd.DataFrame(con)
    con.to_csv(os.path.join(save, "contrasts.csv"), index=False)
    res.groupby(["task", "cond", "pos"]).agg(accuracy=("correct", "mean"), partner=("partner_ans", "mean"),
                                            n=("query", "size")).reset_index().to_csv(
        os.path.join(save, "by_position.csv"), index=False)
    json.dump([{k: r[k] for k in ("task", "cond", "query", "answer", "partner", "pos")} |
               {"demos": " ".join(f"{i['input']}: {i['output']};" for i in r["items"][:-1])} for _, r in ex.iterrows()],
              open(os.path.join(save, "examples.json"), "w"), indent=1)
    json.dump({"tasks": args.tasks, "n_shot": args.n_shot, "n_max": args.n_max, "seed": args.seed, "dtype": args.dtype,
               "device": str(dev), "conditions": CONDS, "info": info, "predictions": "notes/cross_mapping_predictions.md"},
              open(os.path.join(save, "run_info.json"), "w"), indent=2)
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False))
    print(con.round(3).to_string(index=False))
    print(f"saved to {save}")


if __name__ == "__main__":
    main()
