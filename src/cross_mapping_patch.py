"""
Confirmatory test of the cross-mapping circuit (predictions: notes/cross_mapping_patch_predictions.md).

pull = logit_diff(CM) - logit_diff(PRESENT), logit_diff = log p(A) - log p(P); prompts from cross_mapping.build with a
new seed (default 7). CM and PRESENT of a query have the same length and slots, so a head's z can be swapped between them.
    P0  the pull replicates (CM - PRESENT logit_diff, bootstrap interval)
    T1  sufficiency: PRESENT run, the set's z at the final position from CM          share created
    T2  necessity:   CM run, the set's z at the final position from PRESENT          share removed
    T3  necessity:   CM run, the set's z on the critical demo's positions from PRESENT share removed
        (and the reverse, demo positions CM -> PRESENT, reported only)
    T5  mean-ablation of QM and R-send: pull / PRESENT logit_diff, with a PRESENT-accuracy precondition
Sets: QM (query-match heads, by rule from the exploratory attention.csv), R-send and S-send (route_lesion run_info),
each with --n_control controls (same count per layer, from no set and no task's LTH).
Usage:
    python src/cross_mapping_patch.py
Outputs: output/<model>/across_tasks/cross_mapping_patch[_tag]/{patch_per_prompt.csv, patch_effects.csv,
         lesion_per_prompt.csv, lesion_effects.csv, replication.csv, run_info.json}
"""
import argparse
import contextlib
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cross_mapping import build  # noqa: E402
from cross_mapping_mech import demo_slots, run_batch  # noqa: E402
from report_ablation import ablated, head_means  # noqa: E402
from route_utils import lth_kinds, model_dir, pick_device  # noqa: E402
from shared_utils.prompt_utils import build_chunk_labeled_prompts  # noqa: E402

torch.set_grad_enabled(False)
Head = tuple[int, int]
parse = lambda h: tuple(int(x) for x in h[1:].split("H"))
name = lambda lh: f"L{lh[0]}H{lh[1]}"


def query_match_heads(path: str, top: int) -> list[Head]:
    """union over tasks of the top heads by attention to the critical output slot, CM - PRESENT"""
    a = pd.read_csv(path)
    hs = set()
    for _, g in a.groupby("task"):
        hs |= set(g.nlargest(top, "att_output")["head"])
    return sorted((parse(h) for h in hs))


def capture_z(model, ids, L, dev) -> list[torch.Tensor]:
    z, hooks = [None] * L, []
    for l in range(L):
        hooks.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(
            lambda m, a, l=l: z.__setitem__(l, a[0][0].detach().clone())))
    lp = torch.log_softmax(model(torch.tensor([ids], device=dev)).logits[0, -1].float(), -1)
    for h in hooks:
        h.remove()
    return z, lp


@contextlib.contextmanager
def patched(model, src: list[torch.Tensor], heads: list[Head], positions: list[int], dh: int):
    """set the heads' z at the positions to the source run's values"""
    hooks = []
    for layer in sorted({l for l, _ in heads}):
        hs = [h for l, h in heads if l == layer]

        def pre(mod, args, layer=layer, hs=hs):
            x = args[0].clone()
            for h in hs:
                x[0, positions, h * dh:(h + 1) * dh] = src[layer][positions, h * dh:(h + 1) * dh]
            return (x,)
        hooks.append(model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(pre))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def boot_ratio(num: np.ndarray, den: np.ndarray, n_boot: int, rng) -> tuple[float, float, float]:
    idx = rng.integers(0, len(num), (n_boot, len(num)))
    bs = num[idx].mean(1) / den[idx].mean(1)
    return num.mean() / den.mean(), *np.percentile(bs, [2.5, 97.5])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=["next_item", "prev_item"])
    ap.add_argument("--n_shot", type=int, default=10)
    ap.add_argument("--n_max", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7, help="prompt seed; the exploratory run used 42")
    ap.add_argument("--lth_list", default="per_shot")
    ap.add_argument("--sets_from", default=None, help="route_lesion run_info.json (default: this model's)")
    ap.add_argument("--qm_from", default=None, help="exploratory attention.csv (default: this model's cross_mapping_mech)")
    ap.add_argument("--qm_top", type=int, default=6)
    ap.add_argument("--n_control", type=int, default=5)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=None, help="queries per task (smoke test)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks")
    sets_from = args.sets_from or os.path.join(base, "route_lesion", "run_info.json")
    qm_from = args.qm_from or os.path.join(base, "cross_mapping_mech", "attention.csv")
    route = json.load(open(sets_from))["sets"]
    sets = {"QM": query_match_heads(qm_from, args.qm_top), "R-send": [parse(h) for h in route["R-send"]],
            "S-send": [parse(h) for h in route["S-send"]]}
    for n, hs in sets.items():
        print(f"{n} ({len(hs)}): {' '.join(map(name, hs))}", flush=True)
    kinds = lth_kinds(args.save_root, args.model_name, args.n_shot, args.lth_list)
    used = {parse(h) for h in kinds["head"]} | {parse(h) for hs in route.values() for h in hs} | \
        {h for hs in sets.values() for h in hs}

    tok = AutoTokenizer.from_pretrained(args.model_name)
    dev = pick_device(args.device)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=getattr(torch, args.dtype),
                                                 attn_implementation="eager").to(dev).eval()
    L, H, dh = model.config.num_hidden_layers, model.config.num_attention_heads, model.config.head_dim
    enc = lambda w: tok(" " + w, add_special_tokens=False)["input_ids"][0]

    groups = []                                           # (set, kind, heads)
    for n, hs in sets.items():
        groups.append((n, "test", hs))
        per_layer = pd.Series([l for l, _ in hs]).value_counts().to_dict()
        for c in range(args.n_control):
            rng = random.Random(f"{args.seed}-{n}-control{c}")
            ctrl = []
            for l, cnt in sorted(per_layer.items()):
                ctrl += rng.sample([(l, h) for h in range(H) if (l, h) not in used], cnt)
            groups.append((n, f"control{c}", ctrl))

    rows = []
    for t in args.tasks:
        r, _ = build(tok, t, args.n_shot, args.n_max, args.seed)
        keep = sorted({x["query"] for x in r if x["cond"] == "PRESENT"})
        if args.limit:
            keep = keep[:args.limit]
        rows += [x for x in r if x["query"] in keep and x["cond"] in ("CTRL", "CM", "PRESENT")]
    for r in rows:
        p = build_chunk_labeled_prompts(r["items"], tok, args.n_shot, [args.n_shot])[0]
        r["ids"], r["slots"] = p["input_ids"], demo_slots(p["roles"], r["pos"])
        r["a"], r["p"] = enc(r["answer"]), enc(r["partner"])
    by = {(r["task"], r["query"], r["cond"]): r for r in rows}

    # patching (T1-T3)
    pr, t0 = [], time.time()
    pairs = sorted({(r["task"], r["query"]) for r in rows})
    for i, (t, q) in enumerate(pairs):
        cm, pres = by[(t, q, "CM")], by[(t, q, "PRESENT")]
        assert len(cm["ids"]) == len(pres["ids"]) and cm["slots"] == pres["slots"], (t, q)
        assert cm["ids"][cm["slots"]["input"]] == cm["p"] and pres["ids"][pres["slots"]["output"]] == pres["p"]
        z_cm, lp_cm = capture_z(model, cm["ids"], L, dev)
        z_pr, lp_pr = capture_z(model, pres["ids"], L, dev)
        ld = lambda lp: float(lp[cm["a"]] - lp[cm["p"]])
        key = {"task": t, "query": q, "ld_CM": ld(lp_cm), "ld_PRESENT": ld(lp_pr)}
        final = [len(cm["ids"]) - 1]
        demo = list(range(cm["slots"]["input"], cm["slots"]["after"] + 1))
        for n, kd, hs in groups:
            for test, target, src, pos in [("T1", pres, z_cm, final), ("T2", cm, z_pr, final),
                                           ("T3", cm, z_pr, demo), ("T3rev", pres, z_cm, demo)]:
                with patched(model, src, hs, pos, dh):
                    lp = torch.log_softmax(model(torch.tensor([target["ids"]], device=dev)).logits[0, -1].float(), -1)
                pr.append(key | {"set": n, "kind": kd, "test": test, "ld_patched": ld(lp),
                                  "partner_ans": float(int(lp.argmax()) == cm["p"])})
        if i % 25 == 0:
            print(f"patching {i}/{len(pairs)} queries, {time.time() - t0:.0f}s", flush=True)
    pr = pd.DataFrame(pr)

    rng = np.random.default_rng(args.seed)
    rep = []
    b = pr.drop_duplicates(["task", "query"])
    for t, g in b.groupby("task"):
        x = (g.ld_CM - g.ld_PRESENT).to_numpy()
        bs = x[rng.integers(0, len(x), (args.n_boot, len(x)))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rep.append({"task": t, "pull": x.mean(), "ci_low": lo, "ci_high": hi, "n": len(x), "P0_pass": bool(hi < 0)})
    rep = pd.DataFrame(rep)

    eff = []
    for (t, n, test), g in pr.groupby(["task", "set", "test"]):
        shares = {}
        for kd, gk in g.groupby("kind"):
            gap = (gk.ld_CM - gk.ld_PRESENT).to_numpy()
            if test in ("T1", "T3rev"):                         # from PRESENT toward CM: share created
                num = (gk.ld_patched - gk.ld_PRESENT).to_numpy()
            else:                                               # from CM toward PRESENT: share removed
                num = (gk.ld_CM - gk.ld_patched).to_numpy()
            shares[kd] = boot_ratio(num, gap, args.n_boot, rng)
        est, lo, hi = shares["test"]
        cmax = max(v[0] for k, v in shares.items() if k != "test")
        eff.append({"task": t, "set": n, "test": test, "share": est, "ci_low": lo, "ci_high": hi,
                    "ctrl_max": cmax, "ctrl_mean": np.mean([v[0] for k, v in shares.items() if k != "test"]),
                    "pass": bool(est >= 0.30 and lo > 0 and est > cmax)})
    eff = pd.DataFrame(eff)

    # T5 lesions
    les = []
    for task in args.tasks:
        tr = [r for r in rows if r["task"] == task]
        lg = [("none", "none", [])] + [g for g in groups if g[0] in ("QM", "R-send")]
        allh = sorted({h for _, _, hs in lg for h in hs})
        means = head_means(model, [r["ids"] for r in tr if r["cond"] == "CTRL"], allh, dh)
        for n, kd, hs in lg:
            with ablated(model, {h: means[h] for h in hs}, dh):
                lps = run_batch(model, [r["ids"] for r in tr], dev)
            for r, lp in zip(tr, lps):
                les.append({"task": task, "set": n, "kind": kd, "cond": r["cond"], "query": r["query"],
                            "correct": float(int(lp.argmax()) == r["a"]),
                            "logit_diff": float(lp[r["a"]] - lp[r["p"]])})
        print(f"lesions {task}: {time.time() - t0:.0f}s", flush=True)
    les = pd.DataFrame(les)
    w = les.pivot_table(index=["task", "set", "kind", "query"], columns="cond", values=["logit_diff", "correct"]).reset_index()
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    w["pull"] = w.logit_diff_CM - w.logit_diff_PRESENT
    agg = w.groupby(["task", "set", "kind"]).agg(pull=("pull", "mean"), present_ld=("logit_diff_PRESENT", "mean"),
                                                 present_acc=("correct_PRESENT", "mean")).reset_index()
    agg["ratio"] = agg.pull / agg.present_ld
    le = []
    for (t, n), g in agg[agg.set != "none"].groupby(["task", "set"]):
        b0 = agg[(agg.task == t) & (agg.set == "none")].iloc[0]
        te, c = g[g.kind == "test"].iloc[0], g[g.kind != "test"]
        weak = lambda v: (b0.ratio - v) / b0.ratio                      # >0: relative pull weaker
        cw = c.ratio.map(weak)
        d_acc = te.present_acc - b0.present_acc
        ok = d_acc > -0.15
        le.append({"task": t, "set": n, "ratio_base": b0.ratio, "ratio": te.ratio, "weakened": weak(te.ratio),
                   "ctrl_weakened_max": cw.max(), "d_present_acc": d_acc, "precondition": bool(ok),
                   "pass": bool(ok and weak(te.ratio) >= 0.25 and weak(te.ratio) > cw.max())})
    le = pd.DataFrame(le)

    save = os.path.join(base, "cross_mapping_patch" + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(save, exist_ok=True)
    pr.to_csv(os.path.join(save, "patch_per_prompt.csv"), index=False)
    eff.to_csv(os.path.join(save, "patch_effects.csv"), index=False)
    les.to_csv(os.path.join(save, "lesion_per_prompt.csv"), index=False)
    le.to_csv(os.path.join(save, "lesion_effects.csv"), index=False)
    rep.to_csv(os.path.join(save, "replication.csv"), index=False)
    json.dump({"status": "CONFIRMATORY", "predictions": "notes/cross_mapping_patch_predictions.md", "tasks": args.tasks,
               "n_shot": args.n_shot, "seed": args.seed, "dtype": args.dtype, "device": str(dev), "limit": args.limit,
               "sets_from": sets_from, "qm_from": qm_from, "qm_top": args.qm_top,
               "sets": {k: [name(h) for h in v] for k, v in sets.items()},
               "controls": {f"{n}/{kd}": [name(h) for h in hs] for n, kd, hs in groups if kd != "test"}},
              open(os.path.join(save, "run_info.json"), "w"), indent=2)
    pd.set_option("display.width", 220)
    print(rep.round(3).to_string(index=False))
    print(eff.round(3).to_string(index=False))
    print(le.round(3).to_string(index=False))
    print(f"saved to {save}")


if __name__ == "__main__":
    main()
