"""Collect the model's own words for each task, to build the answer vocabulary of self_report_v2.py.

On HELD-OUT prompts (a different seed, and none of the query items self_report_v2.py scores), ask the model in free
text what the task is, with the same questions and the same chat template as self_report_v2.py, and save its greedy
answers plus the most frequent words and two-word phrases per task. The 3 answer forms per option are then chosen
from these counts and frozen in datasets/dataset_info/self_report_vocab.json, before any scored prompt is seen.

Usage:  python src/self_report_vocab.py                     (8 tasks, 20 held-out prompts, clean demos)
Output: output/<model>/across_tasks/self_report_vocab/{answers.csv, word_counts.csv}
"""
import argparse
import collections
import os
import re
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from route_utils import PromptMaker, load_model, model_dir, pick_device  # noqa: E402
from self_report_v2 import PHRASINGS, TASKS  # noqa: E402

torch.set_grad_enabled(False)
STOP = set("a an the of to and or in on for with each its it is are be this that these those word words "
           "given list example examples task rule pattern demonstrate demonstrates demonstrated providing "
           "provide finding find which where what between from as by into their them they".split())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--n_prompts", type=int, default=20)
    ap.add_argument("--n_shot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1234, help="held-out seed (self_report_v2.py uses 42)")
    ap.add_argument("--scored_seed", type=int, default=42)
    ap.add_argument("--scored_n_prompts", type=int, default=50)
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()

    tok, model = load_model(args.model_name, pick_device(args.device))
    dev = next(model.parameters()).device
    save_dir = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks", "self_report_vocab")
    os.makedirs(save_dir, exist_ok=True)

    rows = []
    for task in args.tasks:
        opt = TASKS[task]
        kw = dict(n_shot=args.n_shot, input_len=opt.get("input_len", 1), random_demos=opt.get("random_demos", False))
        scored = PromptMaker(tok, task, args.scored_n_prompts, args.scored_seed, **kw)
        pool = PromptMaker(tok, task, len(scored.data), args.seed, **kw)   # every item, held-out demo choice
        banned = set(scored.q_idx)
        q_held = [q for q in pool.q_idx if q not in banned]
        if len(q_held) < args.n_prompts:   # small dataset (country-capital: every item is scored) -> reuse items, but
            pool = PromptMaker(tok, task, len(scored.data), args.seed, **{**kw, "random_demos": True})   # new demo sets
            q_held = list(pool.q_idx)
            print(f"{task}: only {len(scored.data)} items, all scored; using held-out random demo sets instead", flush=True)
        q_held = [q_held[i] for i in torch.randperm(len(q_held), generator=torch.Generator().manual_seed(args.seed))
                  [:args.n_prompts].tolist()]
        for q in q_held:
            demo_text = "".join(f" {d['input']}: {d['output']};" for d in pool.demos[q])
            for phr, (question, _) in PHRASINGS.items():
                text = tok.apply_chat_template([{"role": "user", "content": f"{demo_text}\n\n{question} Answer in a few words."}],
                                               tokenize=False, add_generation_prompt=True, date_string="26 Jul 2024")
                ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
                g = model.generate(ids, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
                ans = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
                rows.append({"task": task, "item": q, "phrasing": phr, "answer": ans})
        print(f"{task}: {len(q_held)} held-out prompts", flush=True)
        if set(args.tasks) == set(TASKS):
            pd.DataFrame(rows).to_csv(os.path.join(save_dir, "answers.csv"), index=False)

    df = pd.DataFrame(rows)
    old = os.path.join(save_dir, "answers.csv")
    if set(args.tasks) != set(TASKS) and os.path.exists(old):   # partial rerun: merge with the other tasks' answers
        prev = pd.read_csv(old)
        df = pd.concat([prev[~prev.task.isin(args.tasks)], df], ignore_index=True)
        df.to_csv(old, index=False)
    counts = []
    for task, sub in df.groupby("task"):
        uni, bi = collections.Counter(), collections.Counter()
        for a in sub.answer:
            w = [x for x in re.findall(r"[a-z]+", a.lower())]
            uni.update(set(x for x in w if x not in STOP))
            bi.update(set(f"{x} {y}" for x, y in zip(w, w[1:]) if not (x in STOP and y in STOP)))
        n = len(sub)
        counts += [{"task": task, "kind": "word", "term": t, "share": c / n} for t, c in uni.most_common(15)]
        counts += [{"task": task, "kind": "phrase", "term": t, "share": c / n} for t, c in bi.most_common(15)]
    pd.DataFrame(counts).to_csv(os.path.join(save_dir, "word_counts.csv"), index=False)
    print(f"saved to {save_dir}")


if __name__ == "__main__":
    main()
