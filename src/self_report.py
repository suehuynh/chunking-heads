"""Self-report of the task: after the few-shot demos, ask the model what rule maps
each input to its output, and score its answer over a closed set of task labels.

Demos are built exactly as in lth_corruption.py / classify_lth.py (PromptMaker: same items, same demo choice),
but the query line is replaced by a question. Four ways of asking:
    plain_cloze  base-style text: demos, then "Question: ... Answer: The rule is: each output is" + label phrase;
                 each candidate phrase is scored by its mean log-probability per token (the summed version,
                 which favours short phrases, is kept as *_sum for reference)
    plain_mc     same text with lettered options (order shuffled per prompt); read the option-letter logits
    chat_cloze   the Instruct chat template, user turn = demos + question; assistant turn starts with the
                 cloze prefix; candidate phrases scored as in plain_cloze
    chat_mc      chat template with lettered options
The label distribution is the softmax over candidates. Calibrated scores (*_cal) subtract, per prompt, the same
scores on a content-free version of the prompt (every demo word a filler, same template and option order), which
removes the model's standing preference for a label or an option letter (contextual calibration).
Per (task, condition, format): rate at which the top label is the task's own label, and its mean probability,
raw and calibrated (chance = 1 / n labels).
A few greedy free-text answers per cell go to examples.json.

Usage:  python src/self_report.py                                  (pilot: clean prompts, all tasks, 50 prompts)
        python src/self_report.py --conditions clean shuffled_pairs animal_outputs --n_prompts 100
Output: output/<model>/across_tasks/self_report[_<tag>]/{per_prompt.csv, summary.csv, examples.json, run_info.json}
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
from route_utils import PromptMaker, load_model, model_dir, pick_device  # noqa: E402

torch.set_grad_enabled(False)

TASKS = {"country-capital": {}, "park-country": {"input_len": 5, "random_demos": True}, "present-past": {},
         "antonym": {}, "synonym": {}, "next_item": {}, "prev_item": {}, "capitalize": {}}
# label -> (cloze continuation after "each output is", multiple-choice option text)
LABELS = {
    "capital": (" the capital city of its input", "the capital city of the input"),
    "country": (" the country its input is in", "the country the input is in"),
    "opposite": (" the opposite of its input", "the opposite (antonym) of the input"),
    "synonym": (" a word with the same meaning as its input", "a word with the same meaning (synonym)"),
    "past": (" the past tense of its input", "the past tense of the input"),
    "capitalized": (" its input with a capital first letter", "the input with a capital first letter"),
    "next": (" the item that comes after its input", "the next item after the input in a sequence"),
    "previous": (" the item that comes before its input", "the previous item before the input in a sequence"),
    "animal": (" an animal", "an animal"),
    "random": (" a random unrelated word", "a random word: there is no rule"),
}
TASK_LABEL = {"country-capital": "capital", "park-country": "country", "antonym": "opposite", "synonym": "synonym",
              "present-past": "past", "capitalize": "capitalized", "next_item": "next", "prev_item": "previous"}
QUESTION = "What is the rule that maps each word before the colon to the word after it?"
CLOZE_PREFIX = "The rule is: each output is"
FORMATS = ["plain_cloze", "plain_mc", "chat_cloze", "chat_mc"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--conditions", nargs="+", default=["clean"])
    ap.add_argument("--formats", nargs="+", default=FORMATS, choices=FORMATS)
    ap.add_argument("--n_shot", type=int, default=10)
    ap.add_argument("--n_prompts", type=int, default=50)
    ap.add_argument("--n_examples", type=int, default=3, help="greedy free-text answers per cell")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None, help="suffix for the output folder")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()

    tok, model = load_model(args.model_name, pick_device(args.device))
    dev = next(model.parameters()).device
    save_dir = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks",
                            "self_report" + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(save_dir, exist_ok=True)
    labels = list(LABELS)
    letters = [chr(ord("A") + i) for i in range(len(labels))]

    def letter_ids(chat: bool):
        ids = []
        for L in letters:   # after "Answer:" the letter usually comes with a space; in chat, without
            e = tok((L if chat else " " + L), add_special_tokens=False)["input_ids"]
            assert len(e) == 1, L
            ids.append(e[0])
        return ids

    def build_text(demo_text: str, fmt: str, order: list[int]) -> str:
        """The prompt up to where the answer is scored."""
        body = f"{demo_text}\n\n{QUESTION}"
        if fmt.endswith("mc"):
            body += "\n" + "\n".join(f"{letters[i]}. {LABELS[labels[j]][1]}" for i, j in enumerate(order))
            body += "\nAnswer with the letter only."
        if fmt.startswith("chat"):
            text = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True,
                                           date_string="26 Jul 2024")   
            return text + (CLOZE_PREFIX if fmt.endswith("cloze") else "")
        return tok.bos_token + body + ("\nAnswer: " + CLOZE_PREFIX if fmt.endswith("cloze") else "\nAnswer:")

    def build_free(demo_text: str, chat: bool) -> str:
        """The question with no options and no answer prefix, for a greedy free-text answer."""
        body = f"{demo_text}\n\n{QUESTION}"
        if chat:
            return tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True,
                                           date_string="26 Jul 2024")   
        return tok.bos_token + body + "\nAnswer:"

    def score_cloze(prefix: str) -> torch.Tensor:
        """summed log-prob of each label phrase after prefix -> [n_labels]"""
        pre = tok(prefix, add_special_tokens=False)["input_ids"]
        conts = [tok(LABELS[l][0], add_special_tokens=False)["input_ids"] for l in labels]
        L = max(len(c) for c in conts)
        ids = torch.full((len(conts), len(pre) + L), tok.eos_token_id or 0, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, c in enumerate(conts):
            ids[i, :len(pre) + len(c)] = torch.tensor(pre + c)
            mask[i, :len(pre) + len(c)] = 1
        logp = model(ids.to(dev), attention_mask=mask.to(dev)).logits.float().log_softmax(-1)
        sums, means = [], []
        for i, c in enumerate(conts):
            pos = torch.arange(len(pre) - 1, len(pre) - 1 + len(c))
            lp = logp[i, pos, torch.tensor(c)]
            sums.append(lp.sum()); means.append(lp.mean())
        return torch.stack(means).cpu(), torch.stack(sums).cpu()

    def score_mc(text: str, chat: bool, order: list[int]) -> torch.Tensor:
        ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
        lg = model(ids).logits[0, -1].float().log_softmax(-1).cpu()[letter_ids(chat)]   # per letter position
        out = torch.empty(len(labels))
        for i, j in enumerate(order):
            out[j] = lg[i]
        return out

    def greedy(text: str, n=24) -> str:
        ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
        g = model.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)

    rows, examples = [], []
    for task in args.tasks:
        opt = TASKS[task]
        pm = PromptMaker(tok, task, args.n_prompts, args.seed, n_shot=args.n_shot, input_len=opt.get("input_len", 1),
                         random_demos=opt.get("random_demos", False))
        for cond in args.conditions:
            crng = random.Random(f"{args.seed}-{cond}")
            orng = random.Random(f"{args.seed}-{task}-{cond}-order")
            for qi, q in enumerate(pm.q_idx):
                items, _ = build_condition(cond, pm.demos[q], pm.data[q], crng)
                demo_text = "".join(f" {it['input']}: {it['output']};" for it in items[:pm.n_shot])
                fl = random.Random(f"{args.seed}-{task}-{q}-null").sample(FILLER_WORDS, 2 * pm.n_shot)
                null_text = "".join(f" {fl[2 * i]}: {fl[2 * i + 1]};" for i in range(pm.n_shot))   # content-free
                order = list(range(len(labels)))
                orng.shuffle(order)
                for fmt in args.formats:
                    chat = fmt.startswith("chat")
                    if fmt.endswith("cloze"):
                        s, s_sum = score_cloze(build_text(demo_text, fmt, order))
                        s0, _ = score_cloze(build_text(null_text, fmt, order))
                    else:
                        s = score_mc(build_text(demo_text, fmt, order), chat, order)
                        s0 = score_mc(build_text(null_text, fmt, order), chat, order)
                        s_sum = s
                    ti = labels.index(TASK_LABEL[task])
                    row = {"task": task, "condition": cond, "format": fmt, "prompt": qi}
                    for tag, sc in (("", s), ("_cal", s - s0), ("_sum", s_sum)):
                        p = sc.softmax(-1)
                        row[f"top_label{tag}"] = labels[int(p.argmax())]
                        row[f"p_task_label{tag}"] = float(p[ti])
                        if tag != "_sum":
                            row.update({f"p{tag}_{l}": float(p[i]) for i, l in enumerate(labels)})
                    rows.append(row)
                    if qi < args.n_examples and fmt.endswith("cloze"):   # one free-text answer per prompt style
                        examples.append({"task": task, "condition": cond, "format": fmt.split("_")[0] + "_free",
                                         "demos": demo_text[:200], "answer": greedy(build_free(demo_text, fmt.startswith("chat")))})
            print(f"{task} {cond} done", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(save_dir, "per_prompt.csv"), index=False)   # saved after every task

    df = pd.DataFrame(rows)
    want = df.task.map(TASK_LABEL)
    modal = lambda s: s.value_counts().index[0]
    summ = (df.assign(top_is_task=df.top_label == want, top_is_task_cal=df.top_label_cal == want,
                      top_is_task_sum=df.top_label_sum == want)
              .groupby(["task", "condition", "format"])
              .agg(n=("prompt", "size"), top_is_task=("top_is_task", "mean"), p_task_label=("p_task_label", "mean"),
                   top_is_task_cal=("top_is_task_cal", "mean"), p_task_label_cal=("p_task_label_cal", "mean"),
                   modal_top=("top_label", modal), modal_top_cal=("top_label_cal", modal),
                   top_is_task_sum=("top_is_task_sum", "mean"))
              .reset_index())
    summ.to_csv(os.path.join(save_dir, "summary.csv"), index=False)
    json.dump(examples, open(os.path.join(save_dir, "examples.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump({"tasks": args.tasks, "conditions": args.conditions, "formats": args.formats, "n_shot": args.n_shot,
               "n_prompts": args.n_prompts, "labels": LABELS, "question": QUESTION, "cloze_prefix": CLOZE_PREFIX,
               "chance": 1 / len(labels), "cloze_score": "mean log-prob per token (sum kept as *_sum)",
               "calibration": "minus the same scores after content-free filler demos (same template, option order)"},
              open(os.path.join(save_dir, "run_info.json"), "w"), indent=2)
    pd.set_option("display.width", 220)
    print("\n" + summ.round(2).to_string(index=False))
    print(f"\nchance = {1 / len(labels):.2f}; saved to {save_dir}")


if __name__ == "__main__":
    main()
