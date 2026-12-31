"""
Cross-task lesions: are the attribute and relational routes separable? (predictions: notes/route_lesion_predictions.md)

For every task with an N-shot classification, mean-ablate a head set and measure accuracy (and the log-probability of
the correct answer) on the clean N-shot prompts. Head sets, all fixed by rule from existing N-shot results:
    R-send / A-send / S-send   sender families from the N-shot sender labels (classify_senders.py) of the tasks: a
                               head is in family F (pair-binding / abstraction-like / induction) if labelled F in
                               >= --min_tasks tasks and no other route family in that many; no LTH of any task
    R-read / A-read            the pair / output-word LTH of all tasks (heads with both kinds are left out)
Each set has --n_control random controls: the same number of heads per layer, from heads in no set and no task's LTH.
Mean-ablation: each head's z (o_proj input) replaced at every position by its mean over that task's clean prompts.
Task groups: relational / attribute by the majority of the task's own pair vs output-word LTH; ties unassigned.

Usage:
    python src/route_lesion.py --n_shot 10 --lth_list per_shot
Outputs: output/<model>/across_tasks/route_lesion[_tag]/{per_prompt.csv, summary.csv, effects.csv, run_info.json}
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_ablation import ablated, head_means  # noqa: E402
from route_utils import PromptMaker, labels_path, load_model, lth_kinds, model_dir, pick_device  # noqa: E402

torch.set_grad_enabled(False)
FAMILY = {"symbolic_induction": "induction", "content_induction": "induction", "symbolic_pair_binding": "pair_binding",
          "content_pair_binding": "pair_binding", "abstraction_like": "abstraction_like"}
ROUTE = {"R-send": "pair_binding", "A-send": "abstraction_like", "S-send": "induction"}
TASK_OPTS = {"park-country": {"input_len": 5, "random_demos": True}}


def parse(h: str) -> tuple[int, int]:
    l, hh = h[1:].split("H")
    return int(l), int(hh)


def sender_families(save_root, model_name, tasks, n_shot, min_tasks, lth: set) -> dict[str, list[str]]:
    rows = []
    for t in tasks:
        d = pd.read_csv(labels_path(save_root, model_name, t, n_shot))
        for h, lab in zip(d["head"], d["label"]):
            for x in str(lab).split("+"):
                if x in FAMILY:
                    rows.append((h, t, FAMILY[x]))
    c = pd.DataFrame(rows, columns=["head", "task", "fam"]).drop_duplicates().groupby(["head", "fam"]).task.nunique()
    c = c.unstack(fill_value=0).reindex(columns=list(ROUTE.values()), fill_value=0)
    out = {}
    for name, fam in ROUTE.items():
        others = [f for f in ROUTE.values() if f != fam]
        keep = c[(c[fam] >= min_tasks) & ~(c[others] >= min_tasks).any(axis=1)].index
        out[name] = sorted((h for h in keep if h not in lth), key=parse)
    return out


def run_prompts(model, prompts, answers, dev, batch=16):
    """accuracy and log p(answer) per prompt, batching prompts of equal length"""
    correct, logp = np.zeros(len(prompts)), np.zeros(len(prompts))
    by_len = {}
    for i, p in enumerate(prompts):
        by_len.setdefault(len(p["input_ids"]), []).append(i)
    for idx in by_len.values():
        for s in range(0, len(idx), batch):
            b = idx[s:s + batch]
            ids = torch.tensor([prompts[i]["input_ids"] for i in b], device=dev)
            lg = model(ids).logits[:, -1].float()
            ans = answers[b].to(dev)
            correct[b] = (lg.argmax(-1) == ans).float().cpu().numpy()
            logp[b] = torch.log_softmax(lg, -1).gather(1, ans[:, None])[:, 0].cpu().numpy()
    return correct, logp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=["antonym", "capitalize", "country-capital", "next_item",
                                                     "present-past", "prev_item", "synonym"])
    ap.add_argument("--set_tasks", nargs="+", default=["antonym", "capitalize", "country-capital", "next_item",
                                                         "present-past", "prev_item", "synonym"],
                    help="tasks whose labels and LTH define the head sets (fixed, whatever --tasks runs)")
    ap.add_argument("--n_shot", type=int, default=10)
    ap.add_argument("--lth_list", default="per_shot")
    ap.add_argument("--n_prompts", type=int, default=100)
    ap.add_argument("--n_control", type=int, default=5)
    ap.add_argument("--min_tasks", type=int, default=4)
    ap.add_argument("--lesions", nargs="+", default=["R-send", "A-send", "S-send", "R-read", "A-read"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()

    kinds = lth_kinds(args.save_root, args.model_name, args.n_shot, args.lth_list)
    all_lth = set(kinds["head"])                     # every task's LTH, including tasks not run
    k = kinds[kinds.task.isin(args.set_tasks)]
    per_head = k.groupby("head").kind.agg(set)
    sets = sender_families(args.save_root, args.model_name, args.set_tasks, args.n_shot, args.min_tasks, all_lth)
    sets["R-read"] = sorted((h for h, s in per_head.items() if "pair" in s and "words_Y" not in s), key=parse)
    sets["A-read"] = sorted((h for h, s in per_head.items() if "words_Y" in s and "pair" not in s), key=parse)
    sets = {n: sets[n] for n in args.lesions}
    groups = {}
    for t in args.tasks:
        kt = k[k.task == t].kind.value_counts()
        p, w = kt.get("pair", 0), kt.get("words_Y", 0)
        groups[t] = "relational" if p > w else "attribute" if w > p else "unassigned"
    print("groups:", groups)
    for n, hs in sets.items():
        print(f"{n} ({len(hs)}): {' '.join(hs)}")

    tok, model = load_model(args.model_name, pick_device(args.device))
    dev = next(model.parameters()).device
    d_head, n_layers, n_heads = model.config.head_dim, model.config.num_hidden_layers, model.config.num_attention_heads
    used = all_lth | {h for hs in sets.values() for h in hs}
    conds = [("none", "none", [])]
    for n, hs in sets.items():
        conds.append((n, "test", [parse(h) for h in hs]))
        per_layer = pd.Series([parse(h)[0] for h in hs]).value_counts().to_dict()
        for r in range(args.n_control):
            rng = random.Random(f"{args.seed}-{n}-control{r}")
            ctrl = []
            for l, cnt in sorted(per_layer.items()):
                pool = [(l, h) for h in range(n_heads) if f"L{l}H{h}" not in used]
                ctrl += rng.sample(pool, cnt)
            conds.append((n, f"control{r}", ctrl))

    rows, t0 = [], time.time()
    for task in args.tasks:
        opt = TASK_OPTS.get(task, {})
        pm = PromptMaker(tok, task, args.n_prompts, args.seed, n_shot=args.n_shot, input_len=opt.get("input_len", 1),
                         random_demos=opt.get("random_demos", False))
        prompts, answers = pm.make("clean")
        all_heads = sorted({h for _, _, hs in conds for h in hs})
        means = head_means(model, [p["input_ids"] for p in prompts], all_heads, d_head)
        for lesion, kind, hs in conds:
            with ablated(model, {h: means[h] for h in hs}, d_head):
                c, lp = run_prompts(model, prompts, answers, dev)
            for i in range(len(prompts)):
                rows.append({"task": task, "group": groups[task], "lesion": lesion, "kind": kind, "prompt": i,
                             "correct": c[i], "logp": lp[i]})
        print(f"{task} done ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    save = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks",
                        "route_lesion" + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(save, exist_ok=True)
    df.to_csv(os.path.join(save, "per_prompt.csv"), index=False)
    summ = df.groupby(["task", "group", "lesion", "kind"]).agg(accuracy=("correct", "mean"), logp=("logp", "mean"),
                                                             n=("prompt", "size")).reset_index()
    summ.to_csv(os.path.join(save, "summary.csv"), index=False)
    eff = []
    for task, g in summ.groupby("task"):
        base = g[g.lesion == "none"].iloc[0]
        for lesion in sets:
            gg = g[g.lesion == lesion]
            test = gg[gg.kind == "test"].iloc[0]
            ctrl = gg[gg.kind != "test"]
            drop, cdrop = base.accuracy - test.accuracy, base.accuracy - ctrl.accuracy
            eff.append({"task": task, "group": base.group, "lesion": lesion, "clean_acc": base.accuracy,
                        "lesion_acc": test.accuracy, "drop": drop, "control_drop_mean": cdrop.mean(),
                        "control_drop_max": cdrop.max(), "outside_controls": bool(drop > cdrop.max()),
                        "effect": drop - cdrop.mean(),
                        "norm_effect": (drop - cdrop.mean()) / base.accuracy if base.accuracy > 0 else np.nan,
                        "logp_effect": (base.logp - test.logp) - (base.logp - ctrl.logp).mean()})
    eff = pd.DataFrame(eff)
    eff.to_csv(os.path.join(save, "effects.csv"), index=False)
    json.dump({"tasks": args.tasks, "n_shot": args.n_shot, "lth_list": args.lth_list, "n_prompts": args.n_prompts,
               "n_control": args.n_control, "min_tasks": args.min_tasks, "set_tasks": args.set_tasks, "seed": args.seed, "groups": groups,
               "sets": sets, "controls": {f"{n}/{kd}": [f"L{l}H{h}" for l, h in hs] for n, kd, hs in conds if kd != "test"},
               "ablation": "mean z over the task's clean prompts, at every position",
               "predictions": "notes/route_lesion_predictions.md"},
              open(os.path.join(save, "run_info.json"), "w"), indent=2)
    pd.set_option("display.width", 240)
    print("\n" + eff.round(2).to_string(index=False))
    print(f"\nsaved to {save}")


if __name__ == "__main__":
    main()
