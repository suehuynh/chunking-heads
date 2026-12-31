"""
Causal test of where the self-report comes from (RQ2; predictions: notes/report_ablation_predictions.md).

Same prompts, changed internals: mean-ablate a group of heads and measure, under the same ablation,
    accuracy   the model's answer on the clean 10-shot prompt
    report     the v2 self-report (self_report_v2.make_reporter: 11 options x 3 frozen forms; questions task and
               common; chat and plain), raw and calibrated. The calibration s0 (content-free filler demos) is computed
               under the same ablation, so calibrated = how much the demos push each option in the ablated model.
Head groups per task, chosen from earlier results:
    pair      the task's pair-dependent LTH            (N-shot classification, kind "pair")
    words_Y   the task's output-word LTH                (kind "words_Y")
    shared    the attention-head senders in the top 10 of the most tasks (path patching, top-15 edges, N shots;
              2026-12-30: L7H28, L7H5)
Each group has --n_control matched controls: random heads in the same layers, none of them an LTH of any task or a
shared sender. Mean-ablation: each head's z (its slice of the o_proj input) replaced at every position by its mean
over the clean few-shot prompts of that task.

With --sets_from (a route_lesion run_info.json), the groups are instead the task's own LTH ("readout") and the
cross-task lesion sets (--lesion_sets), and the controls avoid every set (double-dissociation run,
notes/report_dd_predictions.md).

Usage:
    python src/report_ablation.py --n_shot 10 --lth_list per_shot
    python src/report_ablation.py --sets_from output/<model>/across_tasks/route_lesion/run_info.json --tasks antonym \
        --n_prompts 100 --n_control 5 --tag dd_antonym
Outputs: output/<model>/across_tasks/report_ablation[_tag]/{per_prompt.csv, summary.csv, effects.csv, run_info.json}
"""
import argparse
import contextlib
import json
import os
import random
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lth_corruption import build_condition  # noqa: E402
from route_utils import PromptMaker, load_model, lth_kinds, model_dir, pick_device  # noqa: E402
from self_report_v2 import NULL_WORDS, PHRASINGS, TASK_LABEL, TASKS, make_reporter  # noqa: E402

torch.set_grad_enabled(False)
Head = tuple[int, int]


def shared_senders(base: str, n_shot: int, n: int = 2, top: int = 10) -> list[Head]:
    """attention heads in the top-`top` senders (share of the task's LTH x corruption edges) of the most tasks"""
    f = pd.read_csv(os.path.join(base, "Behavior", f"EP_top15_sender_frequency_{n_shot}shot.csv"))
    f = f[f.sender.str.match(r"^L\d+H\d+$")].assign(w=lambda d: d["count"] / (2 * d.n_lth))
    tops = f.sort_values(["task", "w", "count"], ascending=[True, False, False]).groupby("task").head(top)
    ranked = tops.groupby("sender").size().sort_values(ascending=False)
    return [tuple(int(x) for x in s[1:].split("H")) for s in ranked.index[:n]]


@contextlib.contextmanager
def ablated(model, means: dict[Head, torch.Tensor], d_head: int):
    """mean-ablate the given heads' z (o_proj input) at every position"""
    hooks = []
    for layer in sorted({l for l, _ in means}):
        idx = [(h, means[(l, h)]) for l, h in means if l == layer]

        def pre(mod, args, idx=idx):
            x = args[0].clone()
            for h, m in idx:
                x[..., h * d_head:(h + 1) * d_head] = m.to(x.dtype)
            return (x,)
        hooks.append(model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(pre))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def head_means(model, prompts: list[list[int]], heads: list[Head], d_head: int) -> dict[Head, torch.Tensor]:
    """each head's mean z over the prompts and their positions"""
    sums, count, hooks = {h: 0 for h in heads}, [0], []
    for layer in sorted({l for l, _ in heads}):
        hs = [h for l, h in heads if l == layer]

        def pre(mod, args, layer=layer, hs=hs):
            x = args[0].float()
            for h in hs:
                sums[(layer, h)] = sums[(layer, h)] + x[..., h * d_head:(h + 1) * d_head].sum(dim=(0, 1))
        hooks.append(model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(pre))
    dev = next(model.parameters()).device
    for ids in prompts:
        model(torch.tensor([ids], device=dev))
        count[0] += len(ids)
    for h in hooks:
        h.remove()
    return {h: (sums[h] / count[0]).to(dev) for h in heads}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=["country-capital", "present-past", "antonym", "next_item"])
    ap.add_argument("--n_shot", type=int, default=10)
    ap.add_argument("--lth_list", default="per_shot")
    ap.add_argument("--n_prompts", type=int, default=50)
    ap.add_argument("--n_control", type=int, default=3)
    ap.add_argument("--n_null", type=int, default=3)
    ap.add_argument("--formats", nargs="+", default=["chat", "plain"])
    ap.add_argument("--phrasings", nargs="+", default=["task", "common"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--sets_from", default=None,
                    help="route_lesion run_info.json: lesions = the task's own LTH ('readout') plus --lesion_sets from it")
    ap.add_argument("--lesion_sets", nargs="+", default=["S-send", "R-send"])
    ap.add_argument("--predictions", default="notes/report_ablation_predictions.md")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()

    base = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks")
    kinds = lth_kinds(args.save_root, args.model_name, args.n_shot, args.lth_list)
    shared = shared_senders(base, args.n_shot)
    lesion_sets = json.load(open(args.sets_from))["sets"] if args.sets_from else None
    tok, model = load_model(args.model_name, pick_device(args.device))
    labels, build, score, _ = make_reporter(tok, model)
    d_head, n_heads = model.config.head_dim, model.config.num_attention_heads
    dev = next(model.parameters()).device
    print("shared senders:", [f"L{l}H{h}" for l, h in shared], flush=True)

    rows, info, t0 = [], {}, time.time()
    for task in args.tasks:
        opt = TASKS[task]
        pm = PromptMaker(tok, task, args.n_prompts, args.seed, n_shot=args.n_shot, input_len=opt.get("input_len", 1),
                         random_demos=opt.get("random_demos", False))
        prompts, answers = pm.make("clean")
        crng = random.Random(f"{args.seed}-clean")
        demo_texts = []
        for q in pm.q_idx:
            items, _ = build_condition("clean", pm.demos[q], pm.data[q], crng)
            demo_texts.append("".join(f" {it['input']}: {it['output']};" for it in items[:pm.n_shot]))
        k = kinds[kinds.task == task]
        lth = {tuple(int(x) for x in h[1:].split("H")) for h in k["head"]}
        excl = {tuple(int(x) for x in h[1:].split("H")) for h in kinds["head"]} | set(shared)   # any task's LTH
        if lesion_sets is None:
            groups = {g: [tuple(int(x) for x in h[1:].split("H")) for h in k[k.kind == g]["head"]] for g in ("pair", "words_Y")}
            groups["shared"] = shared
        else:   # double-dissociation run: the task's readout heads + the cross-task lesion sets, fixed by route_lesion
            groups = {"readout": sorted(lth)}
            groups.update({n: [tuple(int(x) for x in h[1:].split("H")) for h in lesion_sets[n]] for n in args.lesion_sets})
            excl |= {tuple(int(x) for x in h[1:].split("H")) for hs in lesion_sets.values() for h in hs}
        groups = {g: hs for g, hs in groups.items() if hs}
        conds = [("none", "none", [])]
        for g, hs in groups.items():
            conds.append((g, "test", hs))
            for r in range(args.n_control):
                rng = random.Random(f"{args.seed}-{task}-{g}-control{r}")
                ctrl = []
                for l in sorted({l for l, _ in hs}):
                    n = sum(1 for x, _ in hs if x == l)
                    ctrl += [(l, h) for h in rng.sample([h for h in range(n_heads) if (l, h) not in excl], n)]
                conds.append((g, f"control{r}", ctrl))
        all_heads = sorted({h for _, _, hs in conds for h in hs})
        means = head_means(model, [p["input_ids"] for p in prompts], all_heads, d_head)
        info[task] = {g: [f"L{l}H{h}" for l, h in hs] for g, hs in groups.items()}
        ti = labels.index(TASK_LABEL[task])

        for group, kind, hs in conds:
            with ablated(model, {h: means[h] for h in hs}, d_head):
                s0 = {}
                for qi, q in enumerate(pm.q_idx):
                    ids = torch.tensor([prompts[qi]["input_ids"]], device=dev)
                    correct = float(model(ids).logits[0, -1].argmax().item() == answers[qi].item())
                    nr = random.Random(f"{args.seed}-{task}-{q}-null")   # the same filler sets as self_report_v2
                    nulls = []
                    for _ in range(args.n_null):
                        ws = [w.capitalize() if nr.random() < 0.5 else w for w in nr.sample(NULL_WORDS, 2 * pm.n_shot)]
                        nulls.append("".join(f" {ws[2 * i]}: {ws[2 * i + 1]};" for i in range(pm.n_shot)))
                    for fmt in args.formats:
                        for phr in args.phrasings:
                            if (q, fmt, phr) not in s0:
                                s0[(q, fmt, phr)] = score([build(n, fmt, phr) for n in nulls]).mean(0)
                            s = score([build(demo_texts[qi], fmt, phr)])[0]
                            cal = s - s0[(q, fmt, phr)]
                            rows.append({"task": task, "group": group, "kind": kind,
                                         "heads": " ".join(f"L{l}H{h}" for l, h in hs), "format": fmt, "phrasing": phr,
                                         "prompt": qi, "query": q, "correct": correct,
                                         "hit_raw": float(int(s.argmax()) == ti), "hit_cal": float(int(cal.argmax()) == ti),
                                         "top_raw": labels[int(s.argmax())], "top_cal": labels[int(cal.argmax())],
                                         "raw_task": float(s[ti]), "cal_task": float(cal[ti])})
            print(f"{task} {group} {kind} done ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    save = os.path.join(base, "report_ablation" + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(save, exist_ok=True)
    df.to_csv(os.path.join(save, "per_prompt.csv"), index=False)
    summ = df.groupby(["task", "group", "kind", "format"]).agg(
        accuracy=("correct", "mean"), hit_raw=("hit_raw", "mean"), hit_cal=("hit_cal", "mean"),
        cal_task=("cal_task", "mean"), raw_task=("raw_task", "mean"), n=("prompt", "size")).reset_index()
    summ.to_csv(os.path.join(save, "summary.csv"), index=False)
    # effects: test and each control minus no ablation; the test counts only outside the controls' range
    eff = []
    for (task, fmt), g in summ.groupby(["task", "format"]):
        base_row = g[g.group == "none"].iloc[0]
        for grp in [x for x in g.group.unique() if x != "none"]:
            gg = g[g.group == grp]
            for m in ["accuracy", "hit_cal", "cal_task", "hit_raw"]:
                test = gg[gg.kind == "test"][m].iloc[0] - base_row[m]
                ctrl = gg[gg.kind != "test"][m] - base_row[m]
                eff.append({"task": task, "format": fmt, "group": grp, "measure": m, "baseline": base_row[m],
                            "test_effect": test, "control_mean": ctrl.mean(), "effect": test - ctrl.mean(),
                            "rel_effect": (test - ctrl.mean()) / base_row[m] if base_row[m] else float("nan"),
                            "control_min": ctrl.min(), "control_max": ctrl.max(),
                            "outside_controls": bool(test < ctrl.min() or test > ctrl.max())})
    eff = pd.DataFrame(eff)
    eff.to_csv(os.path.join(save, "effects.csv"), index=False)
    json.dump({"tasks": args.tasks, "n_shot": args.n_shot, "lth_list": args.lth_list, "n_prompts": args.n_prompts,
               "n_control": args.n_control, "n_null": args.n_null, "formats": args.formats, "phrasings": args.phrasings,
               "seed": args.seed, "groups": info, "shared_senders_from": f"Behavior/EP_top15_sender_frequency_{args.n_shot}shot.csv",
               "ablation": "mean z over the clean few-shot prompts, at every position; s0 under the same ablation",
               "sets_from": args.sets_from, "predictions": args.predictions},
              open(os.path.join(save, "run_info.json"), "w"), indent=2)
    pd.set_option("display.width", 240)
    print("\n" + eff[eff.format == "chat"].round(3).to_string(index=False))
    print(f"\nsaved to {save}")


if __name__ == "__main__":
    main()
