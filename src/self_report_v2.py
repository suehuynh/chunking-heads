"""Self-report of the task, v2: the pilot (self_report.py) with a scoring we can defend.

What the model sees (one prompt; chat format shown, plain format is the same text without the chat template):
    user:      " France: Paris; Japan: Tokyo; ... (10 demos);\n\n<question>"
    assistant: "<prefix>"  + candidate label
with two phrasings by default (question, prefix), and the result must hold across both:
    task     "What task do these examples demonstrate?"                                     "The task is about"
    common   "What do these examples have in common?"                                       "They are all about"
    rule     "What is the rule that maps each word before the colon to the word after it?"  "The rule is about"
             -- kept for reference, not run by default: in the smoke test it picked "reversal" (word order) on 22 of
                24 prompts, even with the task stated, so it measures the wording rather than the report

Scoring
    Each of the 11 options has exactly 3 answer forms (e.g. opposite: antonyms / opposites / opposite words), frozen in
    datasets/dataset_info/self_report_vocab.json and chosen from the model's own free-text answers on held-out prompts
    (self_report_vocab.py). Same number of forms for every option, so no option wins by having more ways to be said.
    s   = log of the option's total probability: logsumexp over its 3 forms of each form's summed log-prob.
    s0  = the same score after content-free demos, averaged over --n_null filler sets (mixed case, no animal words).
    calibrated = s - s0: how much the real demos pushed each option (contextual calibration); length and frequency
    differences between forms cancel, because s0 is computed on the same forms.
    raw (uncalibrated) top label = what the model actually reports; calibrated top label = what the demos pushed.

Conditions
    clean, shuffled_pairs, animal_outputs, ...  (as in lth_corruption.py; same demos, same rng)
    explicit   validity check: clean demos preceded by "Task: <description>." -- the report should be near ceiling.
Accuracy on the real query (demos + test word, argmax == answer) is recorded per prompt, so report can be compared
with doing, prompt by prompt.

Usage:  python src/self_report_v2.py                                   (all tasks, clean + explicit, 50 prompts)
        python src/self_report_v2.py --conditions clean explicit shuffled_pairs animal_outputs
Output: output/<model>/across_tasks/self_report_v2[_<tag>]/{per_prompt.csv, summary.csv, summary_by_phrasing.csv,
        examples.json, run_info.json}
"""
import argparse
import json
import os
import random
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lth_corruption import FILLER_WORDS, build_condition  # noqa: E402
from route_utils import PromptMaker, load_model, model_dir, pick_device  # noqa: E402
from cue_2x2 import TASKS as CUE_TASKS, cue_items  # noqa: E402
from shared_utils.prompt_utils import build_chunk_labeled_prompts  # noqa: E402

torch.set_grad_enabled(False)

TASKS = {"country-capital": {}, "park-country": {"input_len": 5, "random_demos": True}, "present-past": {},
         "antonym": {}, "synonym": {}, "next_item": {}, "prev_item": {}, "capitalize": {}}
VOCAB_FILE = os.path.join("datasets", "dataset_info", "self_report_vocab.json")
TASK_LABEL = {"country-capital": "capital", "park-country": "country", "antonym": "opposite", "synonym": "synonym",
              "present-past": "past", "capitalize": "capitalized", "next_item": "next", "prev_item": "previous"}
EXPLICIT = {"country-capital": "give the capital city of each country", "park-country": "give the country each park is in",
            "present-past": "give the past tense of each verb", "antonym": "give the opposite of each word",
            "synonym": "give a word with the same meaning as each word", "next_item": "give the next item in each sequence",
            "prev_item": "give the previous item in each sequence",
            "capitalize": "write each word with an uppercase first letter"}
PHRASINGS = {"task": ("What task do these examples demonstrate?", "The task is about"),
             "rule": ("What is the rule that maps each word before the colon to the word after it?", "The rule is about"),
             "common": ("What do these examples have in common?", "They are all about")}
FORMATS = ["chat", "plain"]
NULL_WORDS = [w for w in FILLER_WORDS if w != "rabbit"]   # no animals in the content-free demos


def make_reporter(tok, model, vocab: str = VOCAB_FILE):
    """The v2 self-report scorer for a loaded model: (labels, build(demo_text, fmt, phr, preface) -> prompt text,
    score(prefixes) -> [n, n_labels] option scores, greedy(text) -> free text). Shared with report_ablation.py."""
    dev = next(model.parameters()).device
    LABELS = json.load(open(vocab, encoding="utf-8"))["options"]   # option -> its answer forms
    labels = list(LABELS)
    assert set(TASK_LABEL.values()) <= set(labels), "every task needs an option"
    sizes = {len(v) for v in LABELS.values()}
    assert len(sizes) == 1, f"every option needs the same number of forms, got {sizes}"
    forms = [f for l in labels for f in LABELS[l]]
    assert len(set(forms)) == len(forms), "a form appears in two options"
    conts = [tok(" " + f, add_special_tokens=False)["input_ids"] for f in forms]
    owner = torch.tensor([li for li, l in enumerate(labels) for _ in LABELS[l]])   # form -> option index

    def build(demo_text: str, fmt: str, phr: str, preface: str = "") -> str:
        q, prefix = PHRASINGS[phr]
        body = f"{preface}{demo_text}\n\n{q}"
        if fmt == "chat":
            return tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True,
                                           date_string="26 Jul 2024") + prefix
        return tok.bos_token + body + "\nAnswer: " + prefix

    def score(prefixes: list[str]) -> torch.Tensor:
        """for each prefix: log total probability of every option (logsumexp over its forms) -> [n_prefix, n_labels]"""
        pres = [tok(p, add_special_tokens=False)["input_ids"] for p in prefixes]
        rows = [(pi, li) for pi in range(len(pres)) for li in range(len(conts))]
        width = max(len(pres[pi]) + len(conts[li]) for pi, li in rows)
        pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, (pi, li) in enumerate(rows):   # right padding: positions of the real tokens are unchanged
            seq = pres[pi] + conts[li]
            ids[r, :len(seq)] = torch.tensor(seq)
            mask[r, :len(seq)] = 1
        logp = model(ids.to(dev), attention_mask=mask.to(dev)).logits.float().log_softmax(-1).cpu()
        per_form = torch.empty(len(pres), len(conts))
        for r, (pi, li) in enumerate(rows):
            n, c = len(pres[pi]), conts[li]
            per_form[pi, li] = logp[r, torch.arange(n - 1, n - 1 + len(c)), torch.tensor(c)].sum()
        return torch.stack([per_form[:, owner == k].logsumexp(-1) for k in range(len(labels))], -1)

    def greedy(text: str, n=24) -> str:
        ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
        g = model.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)

    return labels, build, score, greedy


def report_row(task, cond, fmt, phr, qi, correct, s, s0, ti, labels) -> dict:
    """one scored prompt: raw (s) and calibrated (s - s0) top option, hit and rank of the task's option"""
    row = {"task": task, "condition": cond, "format": fmt, "phrasing": phr, "prompt": qi, "correct": correct}
    for tag, sc in (("raw", s), ("cal", s - s0)):
        row[f"top_{tag}"] = labels[int(sc.argmax())]
        row[f"hit_{tag}"] = float(int(sc.argmax()) == ti)
        row[f"rank_{tag}"] = int((sc > sc[ti]).sum()) + 1
    row.update({f"cal_{l}": float(v) for l, v in zip(labels, s - s0)})
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--conditions", nargs="+", default=["clean", "explicit"],
                    help="lth_corruption conditions, 'explicit', or the cue_2x2.py cells cue_A+R+ cue_A+R- cue_A-R+ cue_A-R- "
                         "(next_item, prev_item, present-past, antonym only)")
    ap.add_argument("--formats", nargs="+", default=FORMATS, choices=FORMATS)
    ap.add_argument("--phrasings", nargs="+", default=["task", "common"], choices=list(PHRASINGS))
    ap.add_argument("--n_shot", type=int, default=10)
    ap.add_argument("--n_prompts", type=int, default=50)
    ap.add_argument("--n_null", type=int, default=3, help="content-free filler sets averaged for calibration")
    ap.add_argument("--n_examples", type=int, default=2, help="greedy free-text answers per (task, condition)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vocab", default=VOCAB_FILE, help="JSON {'options': {option: [forms]}}")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()

    tok, model = load_model(args.model_name, pick_device(args.device))
    dev = next(model.parameters()).device
    save_dir = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks",
                            "self_report_v2" + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(save_dir, exist_ok=True)
    labels, build, score, greedy = make_reporter(tok, model, args.vocab)
    LABELS = json.load(open(args.vocab, encoding="utf-8"))["options"]
    rows, examples = [], []
    t0 = time.time()
    for task in args.tasks:
        opt = TASKS[task]
        pm = PromptMaker(tok, task, args.n_prompts, args.seed, n_shot=args.n_shot, input_len=opt.get("input_len", 1),
                         random_demos=opt.get("random_demos", False))
        ti = labels.index(TASK_LABEL[task])
        # content-free demos: n_null filler sets per query (dataset index), half the words capitalized;
        # shared by every condition, so a cue_* condition with the same query reuses the same calibration
        def null_sets(q):
            r = random.Random(f"{args.seed}-{task}-{q}-null")
            sets = []
            for _ in range(args.n_null):
                ws = [w.capitalize() if r.random() < 0.5 else w for w in r.sample(NULL_WORDS, 2 * pm.n_shot)]
                sets.append("".join(f" {ws[2 * i]}: {ws[2 * i + 1]};" for i in range(pm.n_shot)))
            return sets
        s0_cache, cue = {}, None
        for cond in args.conditions:
            if cond.startswith("cue_"):   # attribute x relation cells (cue_2x2.py): fixed query, demos vary
                if task not in CUE_TASKS:
                    continue
                cue = cue or cue_items(tok, task, args.n_prompts, args.seed, args.n_shot)
                cell = cond[len("cue_"):]
                for qi, q in enumerate(cue["queries"]):
                    items, ans = cue[cell][q]
                    demo_text = "".join(f" {it['input']}: {it['output']};" for it in items[:-1])
                    ids = torch.tensor([build_chunk_labeled_prompts(items, tok, args.n_shot, [args.n_shot])[0]["input_ids"]], device=dev)
                    ans_id = tok(" " + ans, add_special_tokens=False)["input_ids"][0]
                    correct = float(model(ids).logits[0, -1].argmax().item() == ans_id)
                    for fmt in args.formats:
                        for phr in args.phrasings:
                            key = (q, fmt, phr)
                            if key not in s0_cache:
                                s0_cache[key] = score([build(n, fmt, phr) for n in null_sets(q)]).mean(0)
                            s = score([build(demo_text, fmt, phr)])[0]
                            rows.append({**report_row(task, cond, fmt, phr, qi, correct, s, s0_cache[key], ti, labels), "query": q})
                    if qi < args.n_examples:
                        examples.append({"task": task, "condition": cond, "demos": demo_text[:240],
                                         "answer": greedy(build(demo_text, "chat", "task")[:-len(PHRASINGS['task'][1])])})
                print(f"{task} {cond} done ({time.time() - t0:.0f}s)", flush=True)
                continue
            base = "clean" if cond == "explicit" else cond
            prompts, answers = pm.make(base)   # same rng as build_condition below -> same items
            crng = random.Random(f"{args.seed}-{base}")
            preface = f"Task: {EXPLICIT[task]}.\n" if cond == "explicit" else ""
            for qi, q in enumerate(pm.q_idx):
                items, _ = build_condition(base, pm.demos[q], pm.data[q], crng)
                demo_text = "".join(f" {it['input']}: {it['output']};" for it in items[:pm.n_shot])
                ids = torch.tensor([prompts[qi]["input_ids"]], device=dev)
                correct = float(model(ids).logits[0, -1].argmax().item() == answers[qi].item())
                for fmt in args.formats:
                    for phr in args.phrasings:
                        key = (q, fmt, phr)
                        if key not in s0_cache:
                            s0_cache[key] = score([build(n, fmt, phr) for n in null_sets(q)]).mean(0)
                        s = score([build(demo_text, fmt, phr, preface)])[0]
                        rows.append({**report_row(task, cond, fmt, phr, qi, correct, s, s0_cache[key], ti, labels), "query": q})
                if qi < args.n_examples:
                    examples.append({"task": task, "condition": cond, "demos": (preface + demo_text)[:240],
                                     "answer": greedy(build(demo_text, "chat", "task", preface)[:-len(PHRASINGS['task'][1])])})
            print(f"{task} {cond} done ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(save_dir, "per_prompt.csv"), index=False)

    df = pd.DataFrame(rows)
    modal = lambda s: s.value_counts().index[0]
    agg = dict(n=("prompt", "size"), accuracy=("correct", "mean"),
               hit_raw=("hit_raw", "mean"), hit_cal=("hit_cal", "mean"),
               mean_rank_cal=("rank_cal", "mean"), modal_raw=("top_raw", modal), modal_cal=("top_cal", modal))
    by_phr = df.groupby(["task", "condition", "format", "phrasing"]).agg(**agg).reset_index()
    by_phr.to_csv(os.path.join(save_dir, "summary_by_phrasing.csv"), index=False)
    summ = df.groupby(["task", "condition", "format"]).agg(**agg).reset_index()
    rng_cal = by_phr.groupby(["task", "condition", "format"]).hit_cal.agg(["min", "max"]).reset_index()
    summ = summ.merge(rng_cal.rename(columns={"min": "hit_cal_min_phr", "max": "hit_cal_max_phr"}))
    summ.to_csv(os.path.join(save_dir, "summary.csv"), index=False)
    json.dump(examples, open(os.path.join(save_dir, "examples.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump({**{k: getattr(args, k) for k in ("tasks", "conditions", "formats", "phrasings", "n_shot", "n_prompts",
                                                  "n_null", "seed")},
               "options": LABELS, "vocab_file": args.vocab, "phrasings_text": PHRASINGS, "explicit": EXPLICIT, "chance": 1 / len(labels),
               "score": "log total probability of the option: logsumexp over its forms of summed log-prob",
               "calibration": "minus the mean score over n_null content-free filler demo sets (mixed case, no animals)"},
              open(os.path.join(save_dir, "run_info.json"), "w"), indent=2)
    pd.set_option("display.width", 240)
    print("\n" + summ.round(2).to_string(index=False))
    print(f"\nchance = {1 / len(labels):.2f}; saved to {save_dir}")


if __name__ == "__main__":
    main()
