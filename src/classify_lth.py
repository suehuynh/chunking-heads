"""Classify every lexical task head (LTH) of every task by where its task word comes from (claim C7).

Per task, five prompt conditions, each LTH decoded at the final position (top-10 contains a task term):
    clean              Vietnam: Hanoi; England: London; ...; China:
    shuffled_pairs     Vietnam: London; England: Hanoi; ...; China:    pairing broken, words kept
    unrelated_outputs  Vietnam: apple; England: shoe; ...; China:      Y words removed
    random_both        apple: shoe; table: river; ...; China:          only the template and the test word left
    all_filler         apple: shoe; table: river; ...; pencil:         only the template left
plus the OV lens on isolated words: the Y words (and X words, if one token) alone after <bos>, residual
entering the head's layer -> the head's V and O -> decode (iso_Y, iso_X).

Kind, by the task-word rate relative to clean (a condition "keeps" naming if its rate >= --keep * clean):
    weak            clean rate < --min_clean: the head does not name the task on these prompts
    default         all_filler keeps it: no content needed, the head's prior output
    pair            shuffled_pairs loses it: needs correct X-Y pairs
    words_Y         shuffled keeps it, unrelated_outputs loses it: needs the Y words, not the pairing
                    (iso_Y high: a Y word alone is enough, context-free; iso_Y low: only in context)
    words_X         shuffled and unrelated_outputs keep it, random_both loses it: needs the X words
    test_word       all three keep it (all_filler does not): the test word alone is enough
A words_Y head can still name from the test word when the demos are all fillers (random_both > 0): a fallback.
The thresholds are conventions; rates.csv has every rate so borderline heads can be judged directly.

Usage:  python src/classify_lth.py
        python src/classify_lth.py --tasks antonym synonym --n_prompts 100
Output: output/<model>/across_tasks/lth_classification/{rates.csv, run_info.json}
"""
import argparse
import json
import os
import random
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lth_corruption import FILLER_WORDS, build_condition  # noqa: E402
from route_utils import PromptMaker, decode_head, load_model, model_dir, pick_device, positions, task_heads, task_terms  # noqa: E402
from shared_utils.prompt_utils import build_chunk_labeled_prompts  # noqa: E402

torch.set_grad_enabled(False)
TASKS = {"country-capital": {}, "park-country": {"input_len": 5, "random_demos": True}, "present-past": {},
         "antonym": {}, "synonym": {}, "next_item": {"random_demos": True}, "prev_item": {"random_demos": True},
         "capitalize": {}}
CONDS = ["clean", "shuffled_pairs", "unrelated_outputs", "random_both", "all_filler"]


def kind(r: dict, keep: float, min_clean: float) -> str:
    c = r["clean"]
    if c < min_clean:
        return "weak"
    if r["all_filler"] >= keep * c:
        return "default"
    if r["shuffled_pairs"] < keep * c:
        return "pair"
    if r["unrelated_outputs"] < keep * c:   # iso_Y then tells context-free (high) from contextual (low)
        return "words_Y"
    return "test_word" if r["random_both"] >= keep * c else "words_X"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--n_prompts", type=int, default=300)
    ap.add_argument("--n_shot", type=int, default=5, help="shots per prompt")
    ap.add_argument("--lth_list", default="union", choices=["union", "per_shot"],
                    help="heads from the union list, or from the --n_shot list (<n>_shot_<task>_heads...json)")
    ap.add_argument("--file_order_demos", action="store_true",
                    help="demos in dataset order for every task except park-country (as head identification does)")
    ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--min_clean", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()

    tok, model = load_model(args.model_name, pick_device(args.device))
    dev = next(model.parameters()).device
    cfg = model.config
    d_head = cfg.hidden_size // cfg.num_attention_heads
    group = cfg.num_attention_heads // cfg.num_key_value_heads
    layers = model.model.layers
    tag = "" if args.lth_list == "union" and args.n_shot == 5 else f"_{args.n_shot}shot_{args.lth_list}"
    save_dir = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks", "lth_classification" + tag)
    os.makedirs(save_dir, exist_ok=True)

    def w_o(l, h):
        return layers[l].self_attn.o_proj.weight[:, h * d_head:(h + 1) * d_head]

    def run(prompts, lth, answers=None):
        """per head: final-position head output [n, d]; attention to Y-slots [n]; accuracy."""
        z = {h: [None] * len(prompts) for h in lth}
        attn = {h: [None] * len(prompts) for h in lth}
        correct = [None] * len(prompts)
        by_len = {}
        for i, p in enumerate(prompts):
            by_len.setdefault(len(p["input_ids"]), []).append(i)
        for idx_all in by_len.values():
            for s in range(0, len(idx_all), args.batch):
                idx = idx_all[s:s + args.batch]
                zin, hooks = {}, []
                for l in sorted({l for l, _ in lth}):
                    hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(
                        lambda m, a, l=l: zin.__setitem__(l, a[0][:, -1].clone())))
                o = model(torch.tensor([prompts[i]["input_ids"] for i in idx], device=dev), output_attentions=True)
                for hk in hooks:
                    hk.remove()
                pred = o.logits[:, -1].argmax(-1)
                for b, i in enumerate(idx):
                    out_pos = positions(prompts[i]["roles"], "output")
                    for (l, h) in lth:
                        z[(l, h)][i] = zin[l][b, h * d_head:(h + 1) * d_head] @ w_o(l, h).T
                        attn[(l, h)][i] = o.attentions[l][b, h, -1, out_pos].sum().item()
                    if answers is not None:
                        correct[i] = float(pred[b].item() == answers[i].item())
        return ({h: torch.stack(v) for h, v in z.items()}, {h: sum(v) / len(v) for h, v in attn.items()},
                sum(correct) / len(correct) if answers is not None else float("nan"))

    def iso_hidden(words):
        ids = [tok(" " + w)["input_ids"] for w in sorted(set(words))]
        ids = [i for i in ids if len(i) == 2]   # <bos> + one token
        if not ids:
            return None
        return model(torch.tensor(ids, device=dev), output_hidden_states=True).hidden_states

    rows = []
    for task in args.tasks:
        opt = TASKS[task]
        lth = task_heads(args.save_root, args.model_name, task, n_shot=args.n_shot if args.lth_list == "per_shot" else None)
        if not lth:
            print(f"\n{task}: empty LTH list, skipped", flush=True)
            continue
        random_demos = opt.get("random_demos", False) and (task == "park-country" or not args.file_order_demos)
        terms = {"target": task_terms(tok, task)["target"]}
        pm = PromptMaker(tok, task, args.n_prompts, args.seed, n_shot=args.n_shot, input_len=opt.get("input_len", 1),
                         random_demos=random_demos)
        P, A = {}, {}
        for c in CONDS[:-1]:
            P[c], A[c] = pm.make(c)
        crng = random.Random(f"{args.seed}-all_filler")   # random_both with a filler test word
        P["all_filler"] = []
        for q in pm.q_idx:
            items, _ = build_condition("random_both", pm.demos[q], pm.data[q], crng)
            used = {it[k] for it in items[:-1] for k in ("input", "output")}
            items[-1] = {"input": crng.choice([f for f in FILLER_WORDS if f not in used]), "output": items[-1]["output"]}
            P["all_filler"].append(build_chunk_labeled_prompts(items, tok, pm.n_shot, [pm.n_shot])[0])
        n = len(pm.q_idx)
        print(f"\n{task}: {n} prompts, LTH {[f'L{l}H{h}' for l, h in lth]}", flush=True)
        for c in CONDS:
            print(f"  {c:18s} {P[c][0]['prompt']!r}", flush=True)

        res = {c: run(P[c], lth, A.get(c) if c in ("clean", "shuffled_pairs") else None) for c in CONDS}
        iso = {"Y": iso_hidden([d["output"] for q in pm.q_idx for d in pm.demos[q]]),
               "X": iso_hidden([d["input"] for q in pm.q_idx for d in pm.demos[q]])}
        for (l, h) in lth:
            r = {"task": task, "head": f"L{l}H{h}", "n": n}
            for c in CONDS:
                d = decode_head(model, res[c][0][(l, h)], terms)
                r[c] = d["match_target"].mean().item()
                r[f"score_{c}"] = d["score_target"].mean().item()
            r["attn_Y_clean"] = res["clean"][1][(l, h)]
            for side, hs in iso.items():
                if hs is None:
                    r[f"iso_{side}"] = float("nan")
                    continue
                kv = slice((h // group) * d_head, (h // group + 1) * d_head)
                v = layers[l].self_attn.v_proj(layers[l].input_layernorm(hs[l][:, -1]))[..., kv]
                r[f"iso_{side}"] = decode_head(model, v @ w_o(l, h).T, terms)["match_target"].mean().item()
            r["acc_clean"], r["acc_shuffled"] = res["clean"][2], res["shuffled_pairs"][2]
            r["kind"] = kind(r, args.keep, args.min_clean)
            rows.append(r)
        pd.DataFrame(rows).to_csv(os.path.join(save_dir, "rates.csv"), index=False)   # saved after every task

    df = pd.DataFrame(rows)
    json.dump({"tasks": args.tasks, "n_prompts": args.n_prompts, "keep": args.keep, "min_clean": args.min_clean,
               "conditions": CONDS, "task_options": {t: TASKS[t] for t in args.tasks}, "n_shot": args.n_shot,
               "lth_list": args.lth_list, "file_order_demos": args.file_order_demos},
              open(os.path.join(save_dir, "run_info.json"), "w"), indent=2)
    pd.set_option("display.width", 250)
    print("\n" + df[["task", "head", "n"] + CONDS + ["iso_Y", "iso_X", "attn_Y_clean", "acc_clean", "acc_shuffled", "kind"]]
          .round(2).to_string(index=False))
    print("\n" + df.groupby(["task", "kind"]).size().unstack(fill_value=0).to_string())
    print(f"\nsaved to {save_dir}")


if __name__ == "__main__":
    main()
