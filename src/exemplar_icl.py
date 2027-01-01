"""
Prototype vs exemplar task inference (predictions: notes/exemplar_predictions.md).

Target rule T and conflict rule C (next_item / prev_item, both directions). Query Z with a_T = T(Z), a_C = C(Z).
n demos; m are C-demos, the rest T-demos; each demo is SIM (the query's sub-domain, cue_2x2.seq_domain) or DIS (a
different base domain). Within a query, C-demo slots and similar-T slots are fixed, so SIM and DIS cells differ only in
the C-demos' content. Main cells (n = 10): m = 0 x k_T {0, 3}; m {1, 2, 3} x s_C {SIM, DIS} x k_T {0, 3}. Shot cells:
n = 5 (m = 1) and n = 20 (m = 4), k_T = 0.

Per prompt: y_ans = log p(a_C) - log p(a_T); top-1 category; y_lab = mean over the next/prev task heads of
(max C-word logit - max T-word logit) of the head's logit-lens output; attention from the final position to C-demo
outputs (cells m = 2, k_T = 0).
Fit per level and direction: y = b0 + b1 * W_C / (W_C + W_T), demo weight r (SIM) or 1 (DIS); r by grid, bootstrap.
H3: top heads by attention similarity effect on a selection half; uniform attention over demo outputs at the final
position on the held-out half; 5 matched controls. Label override: patch task heads' final-position z from m = 0.

Usage:
    python src/exemplar_icl.py --build_only
    python src/exemplar_icl.py
Outputs: output/<model>/across_tasks/exemplar_icl[_tag]/{per_prompt.csv, cells.csv, fits.csv, checks.csv, h3.csv,
         override.csv, shots.csv, attention_selection.csv, run_info.json}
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
from cue_2x2 import seq_domain  # noqa: E402
from route_utils import load_items, lth_kinds, model_dir, pick_device  # noqa: E402
from shared_utils.prompt_utils import build_chunk_labeled_prompts  # noqa: E402

torch.set_grad_enabled(False)
Head = tuple[int, int]
parse = lambda h: tuple(int(x) for x in h[1:].split("H"))
name = lambda lh: f"L{lh[0]}H{lh[1]}"
R_GRID = np.exp(np.linspace(np.log(0.1), np.log(20), 121))


def unambiguous(data):
    outs = {}
    for x in data:
        outs.setdefault(x["input"], set()).add(x["output"])
    return [x for x in data if len(outs[x["input"]]) == 1]


def build(tok, T: str, C: str, n: int, cells: list[tuple], seed: int, n_sim_T: int = 3):
    """cells: (m, s_C, k_T). Returns prompt rows and skip counts."""
    enc1 = lambda w: len(tok(" " + w, add_special_tokens=False)["input_ids"]) == 1
    dT, dC = unambiguous(load_items(T, tok, 1)), unambiguous(load_items(C, tok, 1))
    fT, fC = {x["input"]: x["output"] for x in dT}, {x["input"]: x["output"] for x in dC}
    dom = lambda w: seq_domain(w)
    base = lambda w: dom(w).split("_")[0]
    queries = sorted(z for z in fT if z in fC and fT[z] != fC[z] and dom(z) != "other"
                     and enc1(z) and enc1(fT[z]) and enc1(fC[z]))
    m_max = max(c[0] for c in cells)
    rows, skipped = [], 0
    for z in queries:
        aT, aC = fT[z], fC[z]
        r = random.Random(f"{seed}-{T}-{n}-{z}")
        banned = {w.lower() for w in (z, aT, aC)}                      # case-insensitive: "march: april" leaks "April"
        ok = lambda x: x["input"].lower() not in banned and x["output"].lower() not in banned
        sim = lambda x: dom(x["input"]) == dom(z)
        dis = lambda x: base(x["input"]) != base(z) and dom(x["input"]) != "other"
        pools = {"T_sim": [x for x in dT if ok(x) and sim(x)], "T_dis": [x for x in dT if ok(x) and dis(x)],
                 "C_sim": [x for x in dC if ok(x) and sim(x)], "C_dis": [x for x in dC if ok(x) and dis(x)]}
        need = {"T_sim": n_sim_T if any(c[2] for c in cells) else 0, "T_dis": n, "C_sim": m_max, "C_dis": m_max}
        if any(len(pools[k]) < need[k] for k in need):
            skipped += 1
            continue
        pick = {}
        used = set()
        for k in ("C_sim", "C_dis", "T_sim", "T_dis"):
            cand = [x for x in pools[k] if x["input"].lower() not in used]
            if len(cand) < need[k]:
                break
            pick[k] = r.sample(cand, need[k])
            used |= {x["input"].lower() for x in pick[k]}
        if len(pick) < 4:
            skipped += 1
            continue
        slots = r.sample(range(n), m_max + (n_sim_T if need["T_sim"] else 0))
        c_slots, t_slots = slots[:m_max], slots[m_max:]
        for m, s_C, k_T in cells:
            demos = list(pick["T_dis"])
            for j, s in enumerate(t_slots[:k_T]):
                demos[s] = pick["T_sim"][j]
            for j, s in enumerate(c_slots[:m]):
                demos[s] = pick["C_sim" if s_C == "SIM" else "C_dis"][j]
            rows.append({"direction": f"{T}>{C}", "T": T, "C": C, "query": z, "a_T": aT, "a_C": aC, "domain": dom(z),
                         "n": n, "m": m, "s_C": s_C, "k_T": k_T, "c_slots": c_slots[:m],
                         "items": demos + [{"input": z, "output": aT}]})
    return rows, {"n_queries": len(queries), "skipped": skipped}


def fit_r(cell: pd.DataFrame, col: str):
    """least squares of y = b0 + b1 * W_C/(W_C+W_T) over the r grid; returns (r, b0, b1, sse)"""
    m, kT, sim, n = (cell[k].to_numpy(float) for k in ("m", "k_T", "is_sim", "n"))
    y = cell[col].to_numpy(float)
    best = None
    for rr in R_GRID:
        wC = m * np.where(sim == 1, rr, 1.0)
        wT = kT * rr + (n - m - kT)
        x = wC / (wC + wT)
        X = np.stack([np.ones_like(x), x], 1)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(((X @ beta - y) ** 2).sum())
        if best is None or sse < best[3]:
            best = (rr, beta[0], beta[1], sse)
    return best


def fit_r_batch(cell: pd.DataFrame, Y: np.ndarray) -> np.ndarray:
    """fit_r for many outcome vectors at once (Y [B, n_cells]); returns the best r per row"""
    m, kT, sim, n = (cell[k].to_numpy(float) for k in ("m", "k_T", "is_sim", "n"))
    sse = []
    for rr in R_GRID:
        wC = m * np.where(sim == 1, rr, 1.0)
        x = wC / (wC + kT * rr + (n - m - kT))
        X = np.stack([np.ones_like(x), x], 1)
        P = X @ np.linalg.pinv(X)
        sse.append(((Y - Y @ P.T) ** 2).sum(1))
    return R_GRID[np.argmin(np.stack(sse, 1), 1)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--pairs", nargs="+", default=["next_item>prev_item", "prev_item>next_item"])
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_top", type=int, default=8)
    ap.add_argument("--n_control", type=int, default=5)
    ap.add_argument("--lth_n_shot", type=int, default=10)
    ap.add_argument("--lth_list", default="per_shot")
    ap.add_argument("--limit", type=int, default=None, help="queries per direction (smoke test)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--build_only", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_name)
    main_cells = [(0, "-", 0), (0, "-", 3)] + [(m, s, k) for m in (1, 2, 3) for s in ("SIM", "DIS") for k in (0, 3)]
    rows, info = [], {}
    for pair in args.pairs:
        T, C = pair.split(">")
        for n, cells in [(10, main_cells), (5, [(1, "SIM", 0), (1, "DIS", 0), (0, "-", 0)]),
                         (20, [(4, "SIM", 0), (4, "DIS", 0), (0, "-", 0)])]:
            r, i = build(tok, T, C, n, cells, args.seed)
            if args.limit:
                keep = sorted({x["query"] for x in r})[:args.limit]
                r = [x for x in r if x["query"] in keep]
            rows += r
            info[f"{pair}/n{n}"] = i | {"n_used": len({x['query'] for x in r})}
    for r in rows:
        p = build_chunk_labeled_prompts(r["items"], tok, r["n"], [r["n"]])[0]
        r["ids"], r["roles"] = p["input_ids"], p["roles"]
        starts = [i for i, ro in enumerate(p["roles"]) if ro == "output" and p["roles"][i - 1] != "output"]
        r["out_pos"] = starts
    print(json.dumps(info, indent=1), flush=True)
    ex = [r for r in rows if r["n"] == 10 and r["m"] == 2 and r["k_T"] == 3][:2]
    for r in ex:
        print(r["direction"], r["s_C"], "|", " ".join(f"{i['input']}:{i['output']}" for i in r["items"][:-1]), "|",
              r["query"], "-> T", r["a_T"], "/ C", r["a_C"])
    if args.build_only:
        return

    dev = pick_device(args.device)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=getattr(torch, args.dtype),
                                                 attn_implementation="eager").to(dev).eval()
    cfg = model.config
    L, H, dh = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.head_dim
    group = H // cfg.num_key_value_heads
    layers = model.model.layers
    W_U, nw = model.lm_head.weight.float(), model.model.norm.weight.float()
    words = json.load(open(os.path.join("datasets", "dataset_info", "task_relation_dict.json")))
    wid = lambda ws: sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ws} |
                            {tok(" " + w, add_special_tokens=False)["input_ids"][0] for w in ws})
    WORDS = {t: torch.tensor(wid(words[t]), device=dev) for t in ("next_item", "prev_item")}
    kinds = lth_kinds(args.save_root, args.model_name, args.lth_n_shot, args.lth_list)
    lab_heads = sorted(parse(h) for h in kinds[kinds.task.isin(["next_item", "prev_item"])]["head"])
    all_lth = {parse(h) for h in kinds["head"]}
    print("label heads:", [name(h) for h in lab_heads], flush=True)
    enc = lambda w: tok(" " + w, add_special_tokens=False)["input_ids"][0]

    def forward(r, att=False, z_patch=None, uniform=None):
        """one prompt. z_patch {head: z}: set final-position z. uniform [heads]: final-position attention of these
        heads replaced by uniform weights over the demo-output positions."""
        cap, store, hooks = {}, {}, []
        lab_layers = {l for l, _ in lab_heads}
        uni_layers = {l for l, _ in (uniform or [])}
        for l in uni_layers:
            hooks.append(layers[l].self_attn.v_proj.register_forward_hook(
                lambda mod, a, o, l=l: store.__setitem__(l, o)))
        for l in sorted(lab_layers | uni_layers | {l for l, _ in (z_patch or {})}):
            def pre(mod, a, l=l):
                z = a[0]
                if (z_patch and any(hl == l for hl, _ in z_patch)) or l in uni_layers:
                    z = z.clone()
                    for (hl, h) in (uniform or []):
                        if hl == l:
                            kv = h // group
                            v = store[l][0, r["out_pos"], kv * dh:(kv + 1) * dh]
                            z[0, -1, h * dh:(h + 1) * dh] = v.mean(0)
                    for (hl, h), val in (z_patch or {}).items():
                        if hl == l:
                            z[0, -1, h * dh:(h + 1) * dh] = val
                cap[l] = z[0, -1].detach().clone()
                return (z,)
            hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
        o = model(torch.tensor([r["ids"]], device=dev), output_attentions=att)
        for hk in hooks:
            hk.remove()
        lp = torch.log_softmax(o.logits[0, -1].float(), -1)
        aT, aC = enc(r["a_T"]), enc(r["a_C"])
        top = int(lp.argmax())
        outs = {enc(i["output"]) for i in r["items"][:-1]}
        cat = "target" if top == aT else "conflict" if top == aC else "copy" if top in outs else "other"
        lab = []
        for l, h in lab_heads:
            W = layers[l].self_attn.o_proj.weight[:, h * dh:(h + 1) * dh].float()
            v = W @ cap[l][h * dh:(h + 1) * dh].float()
            lg = W_U @ (v / torch.sqrt(v.pow(2).mean() + 1e-6) * nw)
            lab.append(float(lg[WORDS[r["C"]]].max() - lg[WORDS[r["T"]]].max()))
        out = {"y_ans": float(lp[aC] - lp[aT]), "category": cat, "correct": float(top == aT), "y_lab": float(np.mean(lab))}
        if att:
            A = torch.stack([a[0, :, -1].float() for a in o.attentions])          # [L, H, T]
            idx = [r["out_pos"][s] for s in r["c_slots"]]
            out["att_C"] = A[:, :, idx].sum(-1).cpu().numpy() if idx else None
        out["z_lab"] = {hd: cap[hd[0]][hd[1] * dh:(hd[1] + 1) * dh].clone() for hd in lab_heads}
        return out

    # ---- main pass
    res, att_rows, zcache, t0 = [], [], {}, time.time()
    for i, r in enumerate(rows):
        need_att = r["n"] == 10 and r["m"] == 2 and r["k_T"] == 0
        o = forward(r, att=need_att)
        key = {k: r[k] for k in ("direction", "T", "C", "query", "domain", "n", "m", "s_C", "k_T")}
        res.append(key | {k: o[k] for k in ("y_ans", "y_lab", "category", "correct")})
        if need_att:
            att_rows.append(key | {"att": o["att_C"]})
        if r["n"] == 10 and r["m"] == 0 and r["k_T"] == 0:
            zcache[(r["direction"], r["query"])] = o["z_lab"]
        if i % 200 == 0:
            print(f"main {i}/{len(rows)}, {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(res)
    rng = np.random.default_rng(args.seed)
    main = res[res.n == 10].assign(is_sim=lambda d: (d.s_C == "SIM").astype(int))

    # ---- fits and checks
    fits, checks = [], []
    for dname, d in main.groupby("direction"):
        qs = d["query"].unique()
        cellcols = ["m", "s_C", "k_T", "is_sim", "n"]
        piv = {c: d.pivot_table(index="query", columns=["m", "s_C", "k_T"], values=c) for c in ("y_ans", "y_lab")}
        keys = piv["y_ans"].columns
        cell_frame = pd.DataFrame([{"m": m, "s_C": s, "k_T": k, "is_sim": int(s == "SIM"), "n": 10} for m, s, k in keys])
        boots = {c: [] for c in ("y_ans", "y_lab")}
        est = {}
        for c in ("y_ans", "y_lab"):
            est[c] = fit_r(cell_frame.assign(**{c: piv[c].mean().to_numpy()}), c)
        idx = rng.integers(0, len(qs), (args.n_boot, len(qs)))
        arr = {c: piv[c].to_numpy() for c in piv}
        for c in ("y_ans", "y_lab"):
            Yb = np.stack([arr[c][idx[b]].mean(0) for b in range(args.n_boot)])
            boots[c] = list(np.log(fit_r_batch(cell_frame, Yb)))
        for c, lvl in (("y_ans", "answer"), ("y_lab", "label")):
            lo, hi = np.percentile(boots[c], [2.5, 97.5])
            fits.append({"direction": dname, "level": lvl, "r": est[c][0], "log_r": np.log(est[c][0]), "ci_low": lo,
                         "ci_high": hi, "b0": est[c][1], "b1": est[c][2], "n_queries": len(qs)})
        diff = np.array(boots["y_ans"]) - np.array(boots["y_lab"])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        fits.append({"direction": dname, "level": "answer - label", "log_r": np.log(est["y_ans"][0]) - np.log(est["y_lab"][0]),
                     "ci_low": lo, "ci_high": hi, "n_queries": len(qs)})
        # checks
        b0 = d[(d.m == 0) & (d.k_T == 0)]
        checks.append({"direction": dname, "check": "M1 accuracy m=0,k_T=0", "value": b0.correct.mean(), "pass": bool(b0.correct.mean() >= 0.6)})
        dis = d[(d.k_T == 0) & (d.s_C.isin(["DIS", "-"]))].pivot_table(index="query", columns="m", values="y_ans")
        slope = np.polyfit([0, 1, 2, 3], dis[[0, 1, 2, 3]].to_numpy().T, 1)[0]
        bs = slope[rng.integers(0, len(slope), (args.n_boot, len(slope)))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        checks.append({"direction": dname, "check": "M3 slope of y_ans with m", "value": slope.mean(), "ci_low": lo, "ci_high": hi, "pass": bool(lo > 0)})
        for m in (1, 2, 3):
            w = d[(d.m == m) & (d.k_T == 0)].pivot_table(index="query", columns="s_C", values=["y_ans", "y_lab"])
            for c in ("y_ans", "y_lab"):
                x = (w[(c, "SIM")] - w[(c, "DIS")]).to_numpy()
                bs = x[rng.integers(0, len(x), (args.n_boot, len(x)))].mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                checks.append({"direction": dname, "check": f"delta_sim {c} m={m}", "value": x.mean(), "ci_low": lo, "ci_high": hi, "pass": bool(lo > 0)})
    m0 = main[(main.m == 0) & (main.k_T == 0)].copy()
    m0["s_next"] = np.where(m0["T"] == "next_item", -m0.y_lab, m0.y_lab)     # next-words minus prev-words
    a, b = m0[m0["T"] == "next_item"].s_next, m0[m0["T"] == "prev_item"].s_next
    dprime = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
    checks.append({"direction": "both", "check": "M2 label d' next vs prev", "value": dprime, "pass": bool(dprime >= 1.0)})
    fits, checks = pd.DataFrame(fits), pd.DataFrame(checks)

    # ---- H3 and label override
    sel_rng = random.Random(f"{args.seed}-split")
    att = pd.DataFrame(att_rows)
    h3, ov, att_sel = [], [], []
    for dname in main.direction.unique():
        qs = sorted(main[main.direction == dname]["query"].unique())
        sel = set(sel_rng.sample(qs, len(qs) // 2))
        a_d = att[(att.direction == dname) & att["query"].isin(sel)]
        simA = np.mean(np.stack(a_d[a_d.s_C == "SIM"].att.tolist()), 0)
        disA = np.mean(np.stack(a_d[a_d.s_C == "DIS"].att.tolist()), 0)
        eff = simA - disA
        order = np.dstack(np.unravel_index(np.argsort(-eff, axis=None), eff.shape))[0]
        top = [tuple(int(v) for v in x) for x in order[:args.n_top]]
        att_sel += [{"direction": dname, "head": f"L{l}H{h}", "att_sim_effect": float(eff[l, h])} for l, h in map(tuple, order[:30])]
        groups = [("top", "test", top)]
        per_layer = pd.Series([l for l, _ in top]).value_counts().to_dict()
        for c in range(args.n_control):
            cr = random.Random(f"{args.seed}-{dname}-control{c}")
            ctrl = []
            for l, cnt in sorted(per_layer.items()):
                ctrl += cr.sample([(l, h) for h in range(H) if (l, h) not in set(top) | all_lth], cnt)
            groups.append(("top", f"control{c}", ctrl))
        held = [q for q in qs if q not in sel]
        byq = {(r["query"], r["m"], r["s_C"], r["k_T"]): r for r in rows
               if r["direction"] == dname and r["n"] == 10 and r["query"] in held}
        for q in held:
            for _, kd, hs in groups:
                for cell in [(2, "SIM", 0), (2, "DIS", 0), (0, "-", 0)]:
                    o = forward(byq[(q, *cell)], uniform=hs)
                    h3.append({"direction": dname, "kind": kd, "heads": " ".join(map(name, hs)), "query": q,
                               "m": cell[0], "s_C": cell[1], "y_ans": o["y_ans"], "correct": o["correct"]})
            o = forward(byq[(q, 2, "SIM", 0)], z_patch=zcache[(dname, q)])
            ov.append({"direction": dname, "query": q, "y_ans_patched": o["y_ans"]})
        print(f"H3 {dname}: {time.time() - t0:.0f}s", flush=True)
    h3, ov = pd.DataFrame(h3), pd.DataFrame(ov)
    h3_eff = []
    basecell = main.set_index(["direction", "query", "m", "s_C", "k_T"])
    for (dname, kd), g in h3.groupby(["direction", "kind"]):
        w = g[g.m == 2].pivot_table(index="query", columns="s_C", values="y_ans")
        qs = w.index
        b_sim = basecell.loc[[(dname, q, 2, "SIM", 0) for q in qs], "y_ans"].to_numpy()
        b_dis = basecell.loc[[(dname, q, 2, "DIS", 0) for q in qs], "y_ans"].to_numpy()
        gap0, gap1 = b_sim - b_dis, (w["SIM"] - w["DIS"]).to_numpy()
        num = gap0 - gap1
        idx = rng.integers(0, len(qs), (args.n_boot, len(qs)))
        bs = num[idx].mean(1) / gap0[idx].mean(1)
        acc0 = basecell.loc[[(dname, q, 0, "-", 0) for q in qs], "correct"].mean()
        acc1 = g[g.m == 0].correct.mean()
        h3_eff.append({"direction": dname, "kind": kd, "heads": g.heads.iloc[0], "share_removed": num.mean() / gap0.mean(),
                       "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5), "d_acc_m0": acc1 - acc0})
    h3_eff = pd.DataFrame(h3_eff)
    for dname in h3_eff.direction.unique():
        e = h3_eff[h3_eff.direction == dname]
        t = e[e.kind == "test"].index[0]
        cmax = e[e.kind != "test"].share_removed.max()
        h3_eff.loc[t, "ctrl_max"] = cmax
        h3_eff.loc[t, "pass"] = bool(e.loc[t, "share_removed"] >= 0.5 and e.loc[t, "ci_low"] > 0 and
                                     e.loc[t, "share_removed"] > cmax and e.loc[t, "d_acc_m0"] > -0.15)
    ov_sum = []
    for dname, g in ov.groupby("direction"):
        qs = g["query"].to_numpy()
        ysim = basecell.loc[[(dname, q, 2, "SIM", 0) for q in qs], "y_ans"].to_numpy()
        y0 = basecell.loc[[(dname, q, 0, "-", 0) for q in qs], "y_ans"].to_numpy()
        num, den = ysim - g.y_ans_patched.to_numpy(), ysim - y0
        idx = rng.integers(0, len(qs), (args.n_boot, len(qs)))
        bs = num[idx].mean(1) / den[idx].mean(1)
        ov_sum.append({"direction": dname, "share_removed": num.mean() / den.mean(), "ci_low": np.percentile(bs, 2.5),
                       "ci_high": np.percentile(bs, 97.5), "n": len(qs)})
    ov_sum = pd.DataFrame(ov_sum)

    # ---- shots (RQ4)
    shots = []
    for (dname, n), d in res[(res.m > 0) & (res.k_T == 0)].groupby(["direction", "n"]):
        m_share = {5: 1, 10: 2, 20: 4}[n]
        d = d[d.m == m_share]
        w = d.pivot_table(index="query", columns="s_C", values=["y_ans", "y_lab"])
        for c in ("y_ans", "y_lab"):
            x = (w[(c, "SIM")] - w[(c, "DIS")]).dropna().to_numpy()
            bs = x[rng.integers(0, len(x), (args.n_boot, len(x)))].mean(1)
            shots.append({"direction": dname, "n": n, "m": m_share, "measure": c, "delta_sim": x.mean(),
                          "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5), "n_queries": len(x)})
    shots = pd.DataFrame(shots)

    save = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks", "exemplar_icl" + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(save, exist_ok=True)
    res.to_csv(os.path.join(save, "per_prompt.csv"), index=False)
    res.groupby(["direction", "n", "m", "s_C", "k_T"]).agg(
        y_ans=("y_ans", "mean"), y_lab=("y_lab", "mean"), accuracy=("correct", "mean"),
        conflict=("category", lambda c: (c == "conflict").mean()), copy=("category", lambda c: (c == "copy").mean()),
        n_prompts=("query", "size")).reset_index().to_csv(os.path.join(save, "cells.csv"), index=False)
    fits.to_csv(os.path.join(save, "fits.csv"), index=False)
    checks.to_csv(os.path.join(save, "checks.csv"), index=False)
    h3.to_csv(os.path.join(save, "h3_per_prompt.csv"), index=False)
    h3_eff.to_csv(os.path.join(save, "h3.csv"), index=False)
    ov_sum.to_csv(os.path.join(save, "override.csv"), index=False)
    shots.to_csv(os.path.join(save, "shots.csv"), index=False)
    pd.DataFrame(att_sel).to_csv(os.path.join(save, "attention_selection.csv"), index=False)
    json.dump({"predictions": "notes/exemplar_predictions.md", "pairs": args.pairs, "seed": args.seed, "dtype": args.dtype,
               "device": str(dev), "limit": args.limit, "label_heads": [name(h) for h in lab_heads], "info": info,
               "n_top": args.n_top, "n_control": args.n_control, "n_boot": args.n_boot},
              open(os.path.join(save, "run_info.json"), "w"), indent=2)
    pd.set_option("display.width", 220)
    for nm, df in [("checks", checks), ("fits", fits), ("H3", h3_eff), ("label override", ov_sum), ("shots", shots)]:
        print(f"\n{nm}\n", df.round(3).to_string(index=False))
    print(f"saved to {save}")


if __name__ == "__main__":
    main()
