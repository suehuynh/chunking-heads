"""Mediation test of the relay hypothesis for a relation head that does not read the Y-slots (e.g. antonym L9H20):
pair-binding heads write the relation into the Y-slots -> relay heads (layer 7/8 symbolic induction heads)
attend to the Y-slots and carry it to other positions -> the relation head reads it there (via Q and V).

Same C/M prompts as binder_patching.py (M = inputs rotated by one: identical Y tokens at identical positions,
only the pairing differs). All patches overwrite heads' z (o_proj input slice) at chosen positions:

    binders M->C                   binders' z at Y-slots from M                       (expect drop: 0.27 -> ~0.12)
    binders M->C + relay frozen    ... and relay heads' z at non-Y positions kept at C (mediation: expect recovery)
    binders M->C + control frozen  ... same, random matched heads instead of relay    (expect no recovery)
    relay M->C (non-Y)             only relay heads' z at non-Y positions from M      (necessity of the relay output)
    relay C->M (non-Y)             only relay heads' z at non-Y positions from C      (sufficiency of the relay output)
    (+ matched controls for the relay-only patches)

Readouts at the last token: relation head's task-term match/score and attention to Y-slots, the --also_read heads' match,
model accuracy.

Heads are not hard-coded. Defaults come from the LTH classification (classify_lth.py) for --n_shot/--lth_list
and the sender labels (classify_senders.py):
    --relation_head auto   the task's strongest pair-dependent LTH (kind "pair", highest clean naming rate)
    --also_read auto       the task's other pair-dependent LTH (extra match_<head> readouts)
    binders                all pair-binding-labelled heads below the relation head's layer
    relay                  symbolic-induction heads in --relay_layers (auto: the two layers below the relation head)

Usage:  python src/relay_mediation.py --d_name antonym --n_shot 10 --lth_list per_shot          (auto heads)
        python src/relay_mediation.py --d_name antonym --relation_head 9,20 --relay_heads 7,5 7,28
Output: <out_root>/<model>/<task>/relay_mediation/                     (5-shot union lists, as before)
        <out_root>/<model>/<task>/relay_mediation_<n>shot/<relation head>/  (any other shot count / list)
        {per_prompt.csv, summary.csv, run_info.json}
"""
import argparse
import json
import os
import random
import sys

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lth_corruption import load_items  # noqa: E402
from route_utils import heads_of_kind, labels_path, parse_heads  # noqa: E402
from shared_utils.prompt_utils import build_chunk_labeled_prompts  # noqa: E402

torch.set_grad_enabled(False)


def lh(s: str) -> tuple[int, int]:
    return int(s[1:].split("H")[0]), int(s.split("H")[1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--d_name", default="antonym")
    ap.add_argument("--relation_head", default="auto", metavar="LAYER,HEAD",
                    help="auto: the task's strongest pair-dependent LTH from the classification")
    ap.add_argument("--also_read", nargs="*", default=["auto"], metavar="LAYER,HEAD",
                    help="extra heads whose task-term match is read out (auto: the task's other pair-dependent LTH)")
    ap.add_argument("--relay_heads", nargs="+", default=None, metavar="LAYER,HEAD",
                    help="default: symbolic-induction heads in --relay_layers from the sender labels")
    ap.add_argument("--relay_layers", type=int, nargs="+", default=None,
                    help="layers searched for relay heads (default: the two layers below the relation head)")
    ap.add_argument("--n_prompts", type=int, default=100)
    ap.add_argument("--n_controls", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_shot", type=int, default=5, help="shots per prompt")
    ap.add_argument("--lth_list", default="union", choices=["union", "per_shot"],
                    help="task heads from the union list, or from the --n_shot list (<n>_shot_<task>_heads...json)")
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--save_root", default="output", help="where LTH lists / head labels are read from")
    ap.add_argument("--out_root", default=None, help="where results go (default: save_root)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=torch.float32, attn_implementation="eager").eval()
    cfg = model.config
    d_head = cfg.hidden_size // cfg.num_attention_heads
    layers = model.model.layers
    short = args.model_name.split("/")[-1]
    mdir = os.path.join(args.save_root, short)
    shot_tag = "" if args.n_shot == 5 and args.lth_list == "union" else f"_{args.n_shot}shot"
    pairs = heads_of_kind(args.save_root, args.model_name, args.d_name, "pair", args.n_shot, args.lth_list)
    if args.relation_head == "auto":
        if not pairs:
            sys.exit(f"{args.d_name}: no pair-dependent LTH at {args.n_shot} shots; pass --relation_head")
        RL, RH = pairs[0]
    else:
        RL, RH = parse_heads([args.relation_head])[0]
    rname = f"L{RL}H{RH}"
    also = ([h for h in pairs if h != (RL, RH)] if args.also_read == ["auto"]
            else [h for h in parse_heads(args.also_read) if h != (RL, RH)])
    relay_layers = args.relay_layers or [RL - 2, RL - 1]
    save_dir = os.path.join(args.out_root or args.save_root, short, args.d_name, "relay_mediation" + shot_tag,
                            *([rname] if shot_tag else []))
    os.makedirs(save_dir, exist_ok=True)
    print(f"relation head {rname}; also read {[f'L{l}H{h}' for l, h in also]}; relay layers {relay_layers}", flush=True)
    lth = [tuple(x) for x in json.load(open(os.path.join(
        mdir, args.d_name, "Heads", "MAPS_nnsight",
        f"shared_{args.d_name}_heads_p0.1_k10.json" if args.lth_list == "union"
        else f"{args.n_shot}_shot_{args.d_name}_heads_p0.1_k10.json")))]
    labels = pd.read_csv(labels_path(args.save_root, args.model_name, args.d_name, args.n_shot))
    binders = [lh(h) for h in labels[labels.label.str.contains("pair_binding") & (labels.layer < RL)]["head"]]
    if args.relay_heads:
        relay = [tuple(int(x) for x in h.split(",")) for h in args.relay_heads]
    else:
        relay = [lh(h) for h in labels[labels.label.str.contains("symbolic_induction")
                                       & labels.layer.isin(relay_layers)]["head"]]
    relay = [h for h in relay if h not in binders]   # keep the two sets disjoint
    labelled = {lh(h) for h in labels[labels.label != "other"]["head"]}
    print("binders", [f"L{l}H{h}" for l, h in binders], "\nrelay", [f"L{l}H{h}" for l, h in relay], flush=True)

    terms = json.load(open("datasets/dataset_info/task_relation_dict.json", encoding="utf-8"))[args.d_name]
    ids = set()
    for t in terms:
        for s in {t, " " + t, t.capitalize(), " " + t.capitalize()}:
            e = tok(s, add_special_tokens=False)["input_ids"]
            if len(e) == 1:
                ids.add(e[0])
    term_ids = torch.tensor(sorted(ids))

    # ---------- prompts (identical to binder_patching.py) ----------
    data = load_items(args.d_name, tok, 1)
    rng = random.Random(args.seed)
    q_idx = sorted(rng.sample(range(len(data)), min(args.n_prompts, len(data))))
    P, answers = {"C": [], "M": []}, []
    for q in q_idx:
        n = args.n_shot
        demos = [data[(q - n + j) % len(data)] for j in range(n)]
        mism = [{"input": demos[(j + 1) % n]["input"], "output": d["output"]} for j, d in enumerate(demos)]
        P["C"].append(build_chunk_labeled_prompts(demos + [data[q]], tok, n, [n])[0])
        P["M"].append(build_chunk_labeled_prompts(mism + [data[q]], tok, n, [n])[0])
        answers.append(tok(" " + data[q]["output"], add_special_tokens=False)["input_ids"][0])
    roles = P["C"][0]["roles"]
    seq = len(roles)
    y_pos = [i for i, r in enumerate(roles) if r == "output"]
    non_y = [i for i in range(1, seq) if i not in y_pos]   # everything after BOS except the Y-slots
    for a, b in zip(P["C"], P["M"]):
        assert len(a["input_ids"]) == len(b["input_ids"]) == seq
        assert [a["input_ids"][i] for i in y_pos] == [b["input_ids"][i] for i in y_pos]
    answers = torch.tensor(answers)
    X = {k: torch.tensor([p["input_ids"] for p in v]) for k, v in P.items()}

    def controls(heads, n):
        """random unlabelled non-LTH heads, same per-layer counts, excluding binders/relay/relation head."""
        excl = labelled | set(lth) | set(binders) | set(relay) | {(RL, RH)}
        out = []
        for r in range(n):
            crng = random.Random(f"{args.seed}-relayctrl-{len(heads)}-{r}")
            s = []
            for l in sorted({l for l, _ in heads}):
                c = sum(1 for ll, _ in heads if ll == l)
                s += [(l, h) for h in crng.sample([h for h in range(cfg.num_attention_heads) if (l, h) not in excl], c)]
            out.append(s)
        return out
    ctrl_relay = controls(relay, args.n_controls)
    cap_layers = sorted({l for l, _ in binders + relay + [h for s in ctrl_relay for h in s]})

    def run(key, patches=()):
        """patches: list of (heads, positions, source z {layer: [n, seq, d_model]}). Returns readouts + z."""
        out = {"match": [], "score": [], "attn_y": [], "correct": [], "z": {l: [] for l in cap_layers},
               **{f"match_L{l}H{h}": [] for l, h in also}}
        for s in range(0, len(X[key]), args.batch):
            sl = slice(s, s + args.batch)
            zin, hooks = {}, []
            for l in sorted(set(cap_layers) | {RL} | {l for l, _ in also}):
                def pre(m, a, l=l, sl=sl):
                    x = a[0]
                    todo = [(h, pos, src) for heads, pos, src in patches for (ll, h) in heads if ll == l]
                    if todo:
                        x = x.clone()
                        for h, pos, src in todo:
                            cols = slice(h * d_head, (h + 1) * d_head)
                            x[:, pos, cols] = src[l][sl][:, pos, cols]
                    zin[l] = x
                    return (x,) + tuple(a[1:])
                hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
            o = model(X[key][sl], output_attentions=True)
            for hk in hooks:
                hk.remove()
            for (l, h), mk in [((RL, RH), "match")] + [((l, h), f"match_L{l}H{h}") for l, h in also]:
                cols = slice(h * d_head, (h + 1) * d_head)
                z = zin[l][:, -1, cols] @ layers[l].self_attn.o_proj.weight[:, cols].T
                lg = model.model.norm(z) @ model.lm_head.weight.T
                out[mk].append(torch.isin(lg.topk(10, -1).indices, term_ids).any(-1).float())
                if mk == "match":
                    out["score"].append(lg[:, term_ids].max(-1).values - lg.mean(-1))
            out["attn_y"].append(o.attentions[RL][:, RH, -1, y_pos].sum(-1))
            out["correct"].append((o.logits[:, -1].argmax(-1) == answers[sl]).float())
            for l in cap_layers:
                out["z"][l].append(zin[l])
        res = {k: torch.cat(v) for k, v in out.items() if k != "z"}
        res["z"] = {l: torch.cat(v) for l, v in out["z"].items()}
        return res

    print("source runs ...", flush=True)
    base = {k: run(k) for k in ["C", "M"]}
    zC, zM = base["C"]["z"], base["M"]["z"]
    rows = []
    extra = [f"match_L{l}H{h}" for l, h in also]

    def record(name, kind, rep, r):
        for b in range(len(q_idx)):
            rows.append({"intervention": name, "kind": kind, "rep": rep, "prompt": b,
                         "match": r["match"][b].item(), "score": r["score"][b].item(), "attn_y": r["attn_y"][b].item(),
                         "correct": r["correct"][b].item(), **{k: r[k][b].item() for k in extra}})

    record("C baseline", "baseline", 0, base["C"])
    record("M baseline", "baseline", 0, base["M"])
    bind_M = (binders, y_pos, zM)
    steps = [("binders M->C", "test", 0, "C", [bind_M]),
             ("binders M->C + relay frozen at C", "test", 0, "C", [bind_M, (relay, non_y, zC)]),
             ("relay M->C (non-Y)", "test", 0, "C", [(relay, non_y, zM)]),
             ("relay C->M (non-Y)", "test", 0, "M", [(relay, non_y, zC)])]
    for r, cs in enumerate(ctrl_relay):
        steps += [("binders M->C + control frozen at C", "control", r, "C", [bind_M, (cs, non_y, zC)]),
                  ("control M->C (non-Y)", "control", r, "C", [(cs, non_y, zM)]),
                  ("control C->M (non-Y)", "control", r, "M", [(cs, non_y, zC)])]
    for name, kind, rep, tgt, patches in steps:
        record(name, kind, rep, run(tgt, patches))
        print(f"{name} [{kind} {rep}] done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(save_dir, "per_prompt.csv"), index=False)
    per_rep = df.groupby(["intervention", "kind", "rep"], sort=False)[["match", "score", "attn_y", *extra, "correct"]].mean()
    summ = per_rep.groupby(level=[0, 1], sort=False).agg(["mean", "min", "max"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(os.path.join(save_dir, "summary.csv"))
    json.dump({"relation_head": f"L{RL}H{RH}", "binders": [f"L{l}H{h}" for l, h in binders],
               "relay": [f"L{l}H{h}" for l, h in relay], "relay_layers": relay_layers,
               "also_read": extra, "controls": [[f"L{l}H{h}" for l, h in s] for s in ctrl_relay],
               "n_prompts": len(q_idx), "n_shot": args.n_shot, "lth_list": args.lth_list,
               "sender_labels": labels_path(args.save_root, args.model_name, args.d_name, args.n_shot)},
              open(os.path.join(save_dir, "run_info.json"), "w"), indent=2)
    pd.set_option("display.width", 220)
    print(summ[["match_mean", "match_min", "match_max", "score_mean", "attn_y_mean", *[f"{k}_mean" for k in extra], "correct_mean"]].round(3).to_string())


if __name__ == "__main__":
    main()
