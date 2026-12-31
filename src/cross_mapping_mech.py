"""
EXPLORATORY mechanism of the cross-mapping pull (plan: notes/cross_mapping_mech_plan.md; the pre-registered phase 2 was
conditional on a bar that was not met).

pull = logit_diff(CM) - logit_diff(PRESENT), logit_diff = log p(A) - log p(P). Prompts are rebuilt with
cross_mapping.build (same seed, same queries). Tasks: next_item, prev_item.
    1. attention   from the final position to the critical demo's input, output and following token, every head,
                   CM and PRESENT; the P token is the input slot in CM and the output slot in PRESENT
    2. DLA         each head's (and MLP's) final-position output through the final RMSNorm (that prompt's scale) on
                   W_U[P] - W_U[A]; CM minus PRESENT
    3. lesions     mean-ablation of z at every position (means over the task's CTRL prompts) of the route_lesion sets
                   plus DLA-top5 (circular by construction), each with --n_control matched controls
Usage:
    python src/cross_mapping_mech.py
Outputs: output/<model>/across_tasks/cross_mapping_mech[_tag]/{attention.csv, dla.csv, lesion_per_prompt.csv,
         lesion_effects.csv, run_info.json}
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
from cross_mapping import build  # noqa: E402
from report_ablation import ablated, head_means  # noqa: E402
from route_utils import lth_kinds, model_dir, pick_device  # noqa: E402
from shared_utils.prompt_utils import build_chunk_labeled_prompts  # noqa: E402

torch.set_grad_enabled(False)
Head = tuple[int, int]
parse = lambda h: tuple(int(x) for x in h[1:].split("H"))
name = lambda lh: f"L{lh[0]}H{lh[1]}"


def demo_slots(roles: list[str], k: int) -> dict[str, int]:
    """first token of the k-th (1-based) demo's input and output, and the token after the output"""
    starts = {"input": [], "output": []}
    for i, r in enumerate(roles):
        if r in starts and (i == 0 or roles[i - 1] != r):
            starts[r].append(i)
    o = starts["output"][k - 1]
    end = o
    while roles[end + 1] == "output":
        end += 1
    return {"input": starts["input"][k - 1], "output": o, "after": end + 1}


def run_batch(model, seqs: list[list[int]], dev, bs: int = 32) -> list[torch.Tensor]:
    """final-position log-probs, right padding (causal, so earlier positions are unaffected)"""
    out = []
    for i in range(0, len(seqs), bs):
        chunk = seqs[i:i + bs]
        n = max(map(len, chunk))
        ids = torch.zeros(len(chunk), n, dtype=torch.long)
        mask = torch.zeros(len(chunk), n, dtype=torch.long)
        for j, s in enumerate(chunk):
            ids[j, :len(s)] = torch.tensor(s)
            mask[j, :len(s)] = 1
        lg = model(ids.to(dev), attention_mask=mask.to(dev)).logits.float()
        last = torch.tensor([len(s) - 1 for s in chunk], device=dev)
        out += list(torch.log_softmax(lg[torch.arange(len(chunk), device=dev), last], -1).cpu())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=["next_item", "prev_item"])
    ap.add_argument("--n_shot", type=int, default=10)
    ap.add_argument("--n_max", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lth_list", default="per_shot")
    ap.add_argument("--sets_from", default=None, help="route_lesion run_info.json (default: this model's)")
    ap.add_argument("--n_control", type=int, default=5)
    ap.add_argument("--n_top", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="queries per task (smoke test)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks")
    sets_from = args.sets_from or os.path.join(base, "route_lesion", "run_info.json")
    sets = {k: [parse(h) for h in v] for k, v in json.load(open(sets_from))["sets"].items()}
    kinds = lth_kinds(args.save_root, args.model_name, args.n_shot, args.lth_list)
    all_lth = {parse(h) for h in kinds["head"]}
    tok = AutoTokenizer.from_pretrained(args.model_name)
    dev = pick_device(args.device)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=getattr(torch, args.dtype),
                                                 attn_implementation="eager").to(dev).eval()
    cfg = model.config
    L, H, dh = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.head_dim
    enc = lambda w: tok(" " + w, add_special_tokens=False)["input_ids"][0]
    W_U = model.lm_head.weight.float()
    norm_w = model.model.norm.weight.float()
    eps = model.model.norm.variance_epsilon

    # prompts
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
        assert r["ids"][r["slots"]["input" if r["cond"] == "CM" else "output"]] == r["p"] or r["cond"] == "CTRL"
    print({t: sum(1 for r in rows if r["task"] == t and r["cond"] == "CM") for t in args.tasks}, "queries", flush=True)

    # 1 + 2: attention and DLA, one pass per prompt (CM and PRESENT)
    cap = {}
    hooks = [model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(
        lambda m, a, l=l: cap.__setitem__(("z", l), a[0][0, -1].float())) for l in range(L)]
    hooks += [model.model.layers[l].mlp.register_forward_hook(
        lambda m, a, o, l=l: cap.__setitem__(("mlp", l), o[0, -1].float())) for l in range(L)]
    hooks.append(model.model.norm.register_forward_pre_hook(lambda m, a: cap.__setitem__("resid", a[0][0, -1].float())))
    att_rows, dla_rows, t0 = [], [], time.time()
    for i, r in enumerate([r for r in rows if r["cond"] in ("CM", "PRESENT")]):
        o = model(torch.tensor([r["ids"]], device=dev), output_attentions=True)
        resid = cap["resid"]
        scale = norm_w / torch.sqrt(resid.pow(2).mean() + eps)
        d = (W_U[r["p"]] - W_U[r["a"]]) * scale                                  # pull direction in resid space
        key = {k: r[k] for k in ("task", "cond", "query", "pos", "domain")}
        for l in range(L):
            att = o.attentions[l][0, :, -1].float()                            # [H, T]
            z = cap[("z", l)].view(H, dh)
            Wo = model.model.layers[l].self_attn.o_proj.weight.float().view(-1, H, dh)   # [d_model, H, dh]
            contrib = torch.einsum("dhk,hk->hd", Wo, z) @ d                    # [H]
            for h in range(H):
                att_rows.append(key | {"head": f"L{l}H{h}", **{f"att_{s}": float(att[h, j]) for s, j in r["slots"].items()}})
                dla_rows.append(key | {"comp": f"L{l}H{h}", "dla": float(contrib[h])})
            dla_rows.append(key | {"comp": f"MLP{l}", "dla": float(cap[("mlp", l)] @ d)})
        if i % 50 == 0:
            print(f"pass 1: {i} prompts, {time.time() - t0:.0f}s", flush=True)
    for h in hooks:
        h.remove()
    att, dla = pd.DataFrame(att_rows), pd.DataFrame(dla_rows)

    def cm_minus_present(df, cols, idx):
        w = df.pivot_table(index=["task", "query", idx], columns="cond", values=cols)
        return pd.DataFrame({c: w[(c, "CM")] - w[(c, "PRESENT")] for c in cols}).reset_index()
    # P token: input slot in CM, output slot in PRESENT
    att["att_P"] = np.where(att.cond == "CM", att.att_input, att.att_output)
    att_d = cm_minus_present(att, ["att_P", "att_input", "att_output", "att_after"], "head")
    dla_d = cm_minus_present(dla, ["dla"], "comp")
    dla_t = dla_d.groupby(["task", "comp"]).dla.mean().unstack(0)
    pooled = dla_t.mean(1)
    top = [parse(c) for c in pooled[pooled.index.str.startswith("L")].sort_values(ascending=False).index[:args.n_top]]
    sets["DLA-top5"] = top
    print("DLA-top:", [name(h) for h in top], flush=True)

    # 3: lesions
    used = all_lth | {h for hs in sets.values() for h in hs}
    conds = [("none", "none", [])]
    for n, hs in sets.items():
        conds.append((n, "test", hs))
        per_layer = pd.Series([l for l, _ in hs]).value_counts().to_dict()
        for c in range(args.n_control):
            rng = random.Random(f"{args.seed}-{n}-control{c}")
            ctrl = []
            for l, cnt in sorted(per_layer.items()):
                ctrl += rng.sample([(l, h) for h in range(H) if (l, h) not in used], cnt)
            conds.append((n, f"control{c}", ctrl))
    les, t0 = [], time.time()
    for task in args.tasks:
        tr = [r for r in rows if r["task"] == task]
        clean = [r["ids"] for r in tr if r["cond"] == "CTRL"]
        allh = sorted({h for _, _, hs in conds for h in hs})
        means = head_means(model, clean, allh, dh)
        for ci, (n, kd, hs) in enumerate(conds):
            with ablated(model, {h: means[h] for h in hs}, dh):
                lps = run_batch(model, [r["ids"] for r in tr], dev)
            for r, lp in zip(tr, lps):
                top1 = int(lp.argmax())
                les.append({"task": task, "lesion": n, "kind": kd, "cond": r["cond"], "query": r["query"],
                            "correct": float(top1 == r["a"]), "partner_ans": float(top1 == r["p"]),
                            "logit_diff": float(lp[r["a"]] - lp[r["p"]])})
            if ci % 10 == 0:
                print(f"  {task} lesion {ci + 1}/{len(conds)}, {time.time() - t0:.0f}s", flush=True)
        print(f"lesions {task}: {time.time() - t0:.0f}s", flush=True)
    les = pd.DataFrame(les)
    s = les.pivot_table(index=["task", "lesion", "kind", "query"], columns="cond",
                        values=["logit_diff", "partner_ans", "correct"]).reset_index()
    s.columns = ["_".join(c).strip("_") for c in s.columns]
    s["pull"] = s.logit_diff_CM - s.logit_diff_PRESENT
    agg = s.groupby(["task", "lesion", "kind"]).agg(
        pull=("pull", "mean"), cm_partner=("partner_ans_CM", "mean"), cm_acc=("correct_CM", "mean"),
        present_ld=("logit_diff_PRESENT", "mean"), present_acc=("correct_PRESENT", "mean"),
        ctrl_acc=("correct_CTRL", "mean")).reset_index()
    base_ = agg[agg.lesion == "none"].set_index("task")
    eff = []
    for (t, n), g in agg[agg.lesion != "none"].groupby(["task", "lesion"]):
        b = base_.loc[t]
        test, ctl = g[g.kind == "test"].iloc[0], g[g.kind != "test"]
        weaken = lambda v: (v - b.pull) / -b.pull                          # >0: pull weaker (closer to 0)
        cw = ctl.pull.map(weaken)
        eff.append({"task": t, "lesion": n, "n_heads": len(sets[n]), "base_pull": b.pull, "pull": test.pull,
                    "pull_weakened": weaken(test.pull), "ctrl_weakened_mean": cw.mean(), "ctrl_weakened_min": cw.min(),
                    "ctrl_weakened_max": cw.max(), "beyond_ctrl": weaken(test.pull) - cw.mean(),
                    "outside_all": bool(weaken(test.pull) > cw.max() or weaken(test.pull) < cw.min()),
                    "d_cm_partner": test.cm_partner - b.cm_partner, "d_present_ld": test.present_ld - b.present_ld,
                    "d_present_acc": test.present_acc - b.present_acc, "d_ctrl_acc": test.ctrl_acc - b.ctrl_acc,
                    "ctrl_d_present_ld_mean": (ctl.present_ld - b.present_ld).mean()})
    eff = pd.DataFrame(eff)

    save = os.path.join(base, "cross_mapping_mech" + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(save, exist_ok=True)
    att_sum = att_d.groupby(["task", "head"])[["att_P", "att_input", "att_output", "att_after"]].mean().reset_index()
    att_sum.to_csv(os.path.join(save, "attention.csv"), index=False)
    dla_t.assign(pooled=pooled).reset_index().to_csv(os.path.join(save, "dla.csv"), index=False)
    les.to_csv(os.path.join(save, "lesion_per_prompt.csv"), index=False)
    agg.to_csv(os.path.join(save, "lesion_summary.csv"), index=False)
    eff.to_csv(os.path.join(save, "lesion_effects.csv"), index=False)
    json.dump({"status": "EXPLORATORY", "plan": "notes/cross_mapping_mech_plan.md", "tasks": args.tasks,
               "n_shot": args.n_shot, "seed": args.seed, "dtype": args.dtype, "device": str(dev), "limit": args.limit,
               "sets_from": sets_from, "sets": {k: [name(h) for h in v] for k, v in sets.items()},
               "controls": {f"{n}/{kd}": [name(h) for h in hs] for n, kd, hs in conds if kd.startswith("control")}},
              open(os.path.join(save, "run_info.json"), "w"), indent=2)

    pd.set_option("display.width", 220)
    print("\nattention to P, CM - PRESENT, top 10 per task")
    for t, g in att_sum.groupby("task"):
        print(t, g.nlargest(10, "att_P")[["head", "att_P", "att_input"]].round(3).to_string(index=False))
    print("\nDLA (pull direction), CM - PRESENT, top 12 pooled")
    print(dla_t.assign(pooled=pooled).sort_values("pooled", ascending=False).head(12).round(3).to_string())
    print("\nlesions")
    print(eff[["task", "lesion", "n_heads", "base_pull", "pull", "pull_weakened", "ctrl_weakened_min",
               "ctrl_weakened_max", "outside_all", "d_cm_partner", "d_present_ld"]].round(3).to_string(index=False))
    print(f"saved to {save}")


if __name__ == "__main__":
    main()
