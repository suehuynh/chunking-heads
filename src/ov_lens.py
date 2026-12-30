"""Direction 1: where does the task word come from, the LTH's OV matrix or what is already in the Y-slot?

Part A (lens by depth, no intervention). Take the residual x_l entering layer l (l = 0 .. head layer) at the
    demo-output (Y) slots and decode it two ways:
      OV lens     x_l -> the LTH's layernorm, W_V, W_O (as if the head attended only to that slot) -> final
                  norm -> unembed
      logit lens  x_l -> final norm -> unembed
    for three sources of x: the Y word in the clean prompt (ctx_clean), the same slot in the source prompt
    (ctx_source), and the word alone after <bos> (iso). If iso matches ctx_clean, the task word is a
    context-free property of the token; if only the OV lens shows it, the head is the translator.

Part B (causal, Y-slots only). Replace one component's output (comp = mlp or attn; layer l alone, layers
    0..l cumulatively, or layers 1..l with layer 0 left intact) at the Y-slot positions with its output in the source prompt, in both directions
    (source -> clean: necessity; clean -> source: sufficiency). Read each LTH at the final position:
      real     the head's actual output (its attention may move)
      frozen   sum_p a_base[p] * v_p(patched) W_O, i.e. the head's output with its attention row held at the
               un-patched run, so only what the head reads changes, not where it reads
    plus the head's attention to Y-slots and model accuracy.

Source prompt (--source): `rotated_inputs` (inputs rotated by one demo, Y tokens and positions identical, only
    the pairing differs; default for antonym/synonym) or any lth_corruption condition (default
    `unrelated_outputs`: filler words at the Y-slots).

Usage:  python src/ov_lens.py --d_name country-capital
        python src/ov_lens.py --d_name antonym
Output: output/<model>/<task>/ov_lens/{lens.csv, patch.csv, run_info.json}
"""
import argparse
import json
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from route_utils import PromptMaker, decode_head, load_model, model_dir, pick_device, positions, task_heads, task_terms  # noqa: E402
from shared_utils.prompt_utils import build_chunk_labeled_prompts  # noqa: E402

torch.set_grad_enabled(False)
RELATION_TASKS = {"antonym", "synonym"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--d_name", default="country-capital")
    ap.add_argument("--source", default=None, help="rotated_inputs or an lth_corruption condition")
    ap.add_argument("--max_layer", type=int, default=12, help="patch components in layers 0 .. max_layer-1")
    ap.add_argument("--n_prompts", type=int, default=100)
    ap.add_argument("--input_len", type=int, default=1)
    ap.add_argument("--random_demos", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()
    source = args.source or ("rotated_inputs" if args.d_name in RELATION_TASKS else "unrelated_outputs")

    tok, model = load_model(args.model_name, pick_device(args.device))
    dev = next(model.parameters()).device
    cfg = model.config
    d_head = cfg.hidden_size // cfg.num_attention_heads
    group = cfg.num_attention_heads // cfg.num_key_value_heads
    layers = model.model.layers
    lth = task_heads(args.save_root, args.model_name, args.d_name)
    lth_layers = sorted({l for l, _ in lth})
    terms = {"target": task_terms(tok, args.d_name)["target"]}
    save_dir = os.path.join(model_dir(args.save_root, args.model_name), args.d_name, "ov_lens")
    os.makedirs(save_dir, exist_ok=True)

    # ---------- prompts ----------
    pm = PromptMaker(tok, args.d_name, args.n_prompts, args.seed, input_len=args.input_len, random_demos=args.random_demos)
    P = {"clean": pm.make("clean")[0]}
    answers = pm.make("clean")[1].to(dev)
    if source == "rotated_inputs":
        P["source"] = []
        for q in pm.q_idx:
            d = pm.demos[q]
            rot = [{"input": d[(j + 1) % len(d)]["input"], "output": x["output"]} for j, x in enumerate(d)]
            P["source"].append(build_chunk_labeled_prompts(rot + [pm.data[q]], tok, pm.n_shot, [pm.n_shot])[0])
    else:
        P["source"] = pm.make(source)[0]
    roles = P["clean"][0]["roles"]
    out_pos = positions(roles, "output")
    for k in P:
        assert all(p["roles"] == roles for p in P[k]), f"{k}: prompts are not position-aligned"
    X = {k: torch.tensor([p["input_ids"] for p in v], device=dev) for k, v in P.items()}
    n = len(pm.q_idx)
    print(f"{args.d_name}: {n} prompts, source = {source}, LTH = {[f'L{l}H{h}' for l, h in lth]}\n"
          f" clean  {P['clean'][0]['prompt']!r}\n source {P['source'][0]['prompt']!r}", flush=True)

    def w_o(l, h):
        return layers[l].self_attn.o_proj.weight[:, h * d_head:(h + 1) * d_head]

    def kv(h):
        return slice((h // group) * d_head, (h // group + 1) * d_head)

    def run(key, patch=(), capture=False):
        """patch: [(comp, layer, source output at Y-slots [n, n_out, d])]. Returns per-LTH real z, value
        slices and attention rows at the final position, accuracy; with capture also every component's
        output and the residual entering every layer, at the Y-slots."""
        res = {"z": {h: [] for h in lth}, "v": {h: [] for h in lth}, "attn": {h: [] for h in lth}, "correct": [],
               "comp": {(c, l): [] for c in ("mlp", "attn") for l in range(cfg.num_hidden_layers)}, "hid": []}
        by = {(c, l): src for c, l, src in patch}
        for s in range(0, n, args.batch):
            sl = slice(s, s + args.batch)
            hooks, zin, vout = [], {}, {}
            for l in lth_layers:
                hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(
                    lambda m, a, l=l: zin.__setitem__(l, a[0][:, -1].clone())))
                hooks.append(layers[l].self_attn.v_proj.register_forward_hook(
                    lambda m, a, o, l=l: vout.__setitem__(l, o.clone())))
            for l in range(cfg.num_hidden_layers):
                for c, mod in (("mlp", layers[l].mlp), ("attn", layers[l].self_attn)):
                    if not capture and (c, l) not in by:
                        continue
                    def hook(m, a, o, c=c, l=l, sl=sl):
                        t = o[0] if isinstance(o, tuple) else o
                        if (c, l) in by:
                            t = t.clone()
                            t[:, out_pos] = by[(c, l)][sl].to(t.dtype)
                        if capture:
                            res["comp"][(c, l)].append(t[:, out_pos].clone())
                        return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t
                    hooks.append(mod.register_forward_hook(hook))
            o = model(X[key][sl], output_hidden_states=capture, output_attentions=True)
            for hk in hooks:
                hk.remove()
            for (l, h) in lth:
                res["z"][(l, h)].append(zin[l][:, h * d_head:(h + 1) * d_head] @ w_o(l, h).T)
                res["v"][(l, h)].append(vout[l][:, :, kv(h)])
                res["attn"][(l, h)].append(o.attentions[l][:, h, -1])
            res["correct"].append((o.logits[:, -1].argmax(-1) == answers[sl]).float())
            if capture:
                res["hid"].append(torch.stack([hs[:, out_pos] for hs in o.hidden_states[:-1]]))   # [L, b, n_out, d]
        for k in ("z", "v", "attn"):
            res[k] = {h: torch.cat(v) for h, v in res[k].items()}
        res["correct"] = torch.cat(res["correct"])
        if capture:
            res["comp"] = {k: torch.cat(v) for k, v in res["comp"].items()}
            res["hid"] = torch.cat(res["hid"], 1)
        return res

    def frozen_z(r, base, head):
        l, h = head
        return (base["attn"][head][..., None].to(r["v"][head].dtype) * r["v"][head]).sum(1) @ w_o(l, h).T

    print("base runs ...", flush=True)
    base = {k: run(k, capture=True) for k in P}
    for h in lth:   # the frozen read-out must reproduce the real head output when nothing is patched
        err = (frozen_z(base["clean"], base["clean"], h) - base["clean"]["z"][h]).abs().max().item()
        assert err < 1e-2 * base["clean"]["z"][h].abs().max().item() + 1e-4, f"frozen != real for {h}: {err}"

    # ---------- Part A: lens by depth ----------
    words = sorted({tok.decode(p["input_ids"][i]).strip() for p in P["clean"] for i in out_pos})
    iso_ids = [tok(" " + w)["input_ids"] for w in words]
    iso_ids = torch.tensor([i for i in iso_ids if len(i) == len(iso_ids[0])], device=dev)
    iso = torch.stack([hs[:, -1] for hs in model(iso_ids, output_hidden_states=True).hidden_states[:-1]])   # [L, n_words, d]
    pools = {"ctx_clean": base["clean"]["hid"].flatten(1, 2), f"ctx_{source}": base["source"]["hid"].flatten(1, 2), "iso": iso}
    lrows = []
    for pname, hid in pools.items():
        for l in range(cfg.num_hidden_layers):
            d = decode_head(model, hid[l], terms)
            lrows.append({"pool": pname, "head": "logit_lens", "layer": l, "match": d["match_target"].mean().item(),
                          "score": d["score_target"].mean().item()})
            for (L, H) in lth:
                if l > L:
                    continue
                v = layers[L].self_attn.v_proj(layers[L].input_layernorm(hid[l]))[..., kv(H)]
                d = decode_head(model, v @ w_o(L, H).T, terms)
                lrows.append({"pool": pname, "head": f"L{L}H{H}", "layer": l, "match": d["match_target"].mean().item(),
                              "score": d["score_target"].mean().item()})
    lens = pd.DataFrame(lrows)
    lens.to_csv(os.path.join(save_dir, "lens.csv"), index=False)

    # ---------- Part B: component patching at Y-slots ----------
    prow = []
    def record(direction, comp, mode, layer, r, b):
        acc = r["correct"].mean().item()
        for head in lth:
            real = decode_head(model, r["z"][head], terms)
            fz = decode_head(model, frozen_z(r, b, head), terms)
            prow.append({"direction": direction, "comp": comp, "mode": mode, "layer": layer, "head": f"L{head[0]}H{head[1]}",
                         "match_real": real["match_target"].mean().item(), "match_frozen": fz["match_target"].mean().item(),
                         "score_real": real["score_target"].mean().item(), "score_frozen": fz["score_target"].mean().item(),
                         "attn_out": r["attn"][head][:, out_pos].sum(-1).mean().item(), "accuracy": acc})

    for tgt, src in (("clean", "source"), ("source", "clean")):
        direction = f"{src}->{tgt}"
        record(direction, "none", "baseline", -1, base[tgt], base[tgt])
        for comp in ("mlp", "attn"):
            for l in range(args.max_layer):
                record(direction, comp, "single", l, run(tgt, [(comp, l, base[src]["comp"][(comp, l)])]), base[tgt])
                record(direction, comp, "cumulative", l,
                       run(tgt, [(comp, j, base[src]["comp"][(comp, j)]) for j in range(l + 1)]), base[tgt])
                if l >= 1:   # layer 0 left intact: MLP0's output is close to the token's identity
                    record(direction, comp, "cumulative_from1", l,
                           run(tgt, [(comp, j, base[src]["comp"][(comp, j)]) for j in range(1, l + 1)]), base[tgt])
            print(direction, comp, "done", flush=True)
    patch = pd.DataFrame(prow)
    patch.to_csv(os.path.join(save_dir, "patch.csv"), index=False)
    json.dump({"task": args.d_name, "source": source, "n_prompts": n, "lth": [f"L{l}H{h}" for l, h in lth],
               "n_iso_words": len(iso_ids)}, open(os.path.join(save_dir, "run_info.json"), "w"), indent=2)

    pd.set_option("display.width", 250)
    print("\n=== Part A: top-10 match of the task word, by layer of the Y-slot residual")
    print(lens.pivot_table(index=["head", "pool"], columns="layer", values="match").round(2).to_string())
    for direction in patch.direction.unique():
        d = patch[patch.direction == direction]
        print(f"\n=== Part B {direction}: baseline")
        print(d[d["mode"] == "baseline"][["head", "match_real", "attn_out", "accuracy"]].round(2).to_string(index=False))
        for mode in ("single", "cumulative", "cumulative_from1"):
            for val in ("match_frozen", "match_real"):
                print(f"\n--- {direction} | {mode} | {val}")
                print(d[d["mode"] == mode].pivot_table(index=["head", "comp"], columns="layer", values=val).round(2).to_string())
            print(f"\n--- {direction} | {mode} | accuracy")
            print(d[d["mode"] == mode].groupby(["comp", "layer"]).accuracy.first().unstack().round(2).to_string())
    print(f"\nsaved to {save_dir}")


if __name__ == "__main__":
    main()
