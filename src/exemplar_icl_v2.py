"""
Prototype vs exemplar task inference, v2 (predictions: notes/exemplar_v2_predictions.md).

Rules T and C: english-french and english-spanish, both directions. English query Z, a_T = T(Z), a_C = C(Z).
Similarity = cosine of the model's input embeddings of " Z" and " demo input". SIM: the query's 10 nearest eligible
inputs in the pool; DIS: below the pool's median cosine. 10 demos; m C-demos (SIM or DIS), k_T similar T-demos; slots
fixed within a query. DIS2 (m = 2) is a second dissimilar C set, used only for the H3 null control.

Per prompt: y_ans = log p(a_C) - log p(a_T); top-1 category; y_lab = mean over the 10-shot task heads of both tasks of
(max C-language word logit - max T-language word logit) of the head's logit-lens output.
Fit: y = b0 + b1 * W_C / (W_C + W_T), similar C-demo weight r_C, similar T-demo weight r_T (61 x 61 grid), bootstrap.
H3: top heads by attention to C-demo outputs (SIM - DIS) on a selection half; on the held-out half, swap the SIM
prompt's final-position attention row at those heads for the DIS prompt's row (SIM values kept); null control DIS2 ->
DIS; 5 matched control sets. Label override: task heads' final-position z from m = 0 into SIM m = 2.

Usage:
    python src/exemplar_icl_v2.py --build_only
    python src/exemplar_icl_v2.py
Outputs: output/<model>/across_tasks/exemplar_icl_v2[_tag]/{per_prompt.csv, cells.csv, fits.csv, checks.csv, h3.csv,
         h3_per_prompt.csv, override.csv, shots.csv, attention_selection.csv, examples.txt, run_info.json}
"""
import argparse
import json
import os
import random
import sys
import time
import unicodedata

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from route_utils import model_dir, pick_device, task_heads  # noqa: E402
from shared_utils.prompt_utils import build_chunk_labeled_prompts  # noqa: E402

torch.set_grad_enabled(False)
name = lambda lh: f"L{lh[0]}H{lh[1]}"
R_GRID = np.exp(np.linspace(np.log(0.1), np.log(20), 61))


def norm(w: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", w.lower()) if not unicodedata.combining(c))


def load_task(task: str, tok) -> dict:
    """input -> output for unambiguous items whose input and output are single tokens with a leading space"""
    one = lambda w: len(tok(" " + w, add_special_tokens=False)["input_ids"]) == 1
    data = json.load(open(os.path.join("datasets", "abstractive", f"{task}.json"), encoding="utf-8"))
    outs = {}
    for x in data:
        outs.setdefault(x["input"], set()).add(x["output"])
    return {k: next(iter(v)) for k, v in outs.items() if len(v) == 1 and one(k) and one(next(iter(v)))}


def build(tok, E: torch.Tensor, T: str, C: str, n: int, cells: list[tuple], seed: int, n_sim: int = 10,
          n_sim_T: int = 3, m_dis2: int = 0):
    """cells: (m, s_C, k_T), s_C in {SIM, DIS, DIS2, -}. E: input embedding matrix (float, CPU)."""
    fT, fC = load_task(T, tok), load_task(C, tok)
    emb = lambda w: E[tok(" " + w, add_special_tokens=False)["input_ids"][0]]
    queries = sorted(z for z in fT if z in fC and norm(fT[z]) != norm(fC[z]))
    vocab = sorted(set(fT) | set(fC))
    V = torch.stack([emb(w) for w in vocab])
    V = V / V.norm(dim=-1, keepdim=True)
    vidx = {w: i for i, w in enumerate(vocab)}
    m_max = max(c[0] for c in cells if c[1] in ("SIM", "DIS", "-"))
    rows, skipped = [], 0
    for z in queries:
        aT, aC = fT[z], fC[z]
        r = random.Random(f"{seed}-{T}-{n}-{z}")
        cos = (V @ V[vidx[z]]).numpy()
        ban = {norm(z), norm(aT), norm(aC)}
        ok = lambda w, out: (norm(w) not in ban and norm(out) not in {norm(aT), norm(aC)} and norm(w)[:4] != norm(z)[:4])
        pools = {}
        for side, f in (("T", fT), ("C", fC)):
            el = sorted((w for w in f if ok(w, f[w])), key=lambda w: -cos[vidx[w]])
            med = np.median([cos[vidx[w]] for w in el])
            pools[side + "_sim"] = [(w, f[w]) for w in el[:n_sim]]
            pools[side + "_dis"] = [(w, f[w]) for w in el if cos[vidx[w]] < med]
        need = [("C_sim", "C_sim", m_max), ("C_dis", "C_dis", m_max), ("C_dis2", "C_dis", m_dis2),
                ("T_sim", "T_sim", n_sim_T if any(c[2] for c in cells) else 0), ("T_dis", "T_dis", n)]
        pick, used = {}, set()
        for key, pool, k in need:
            cand = [x for x in pools[pool] if norm(x[0]) not in used]
            if len(cand) < k:
                break
            pick[key] = r.sample(cand, k)
            used |= {norm(x[0]) for x in pick[key]}
        if len(pick) < len(need):
            skipped += 1
            continue
        slots = r.sample(range(n), m_max + len(pick["T_sim"]))
        c_slots, t_slots = slots[:m_max], slots[m_max:]
        for m, s_C, k_T in cells:
            demos = [{"input": w, "output": o} for w, o in pick["T_dis"]]
            for j, s in enumerate(t_slots[:k_T]):
                demos[s] = {"input": pick["T_sim"][j][0], "output": pick["T_sim"][j][1]}
            src = {"SIM": "C_sim", "DIS": "C_dis", "DIS2": "C_dis2"}.get(s_C)
            for j, s in enumerate(c_slots[:m]):
                demos[s] = {"input": pick[src][j][0], "output": pick[src][j][1]}
            rows.append({"direction": f"{T}>{C}", "T": T, "C": C, "query": z, "a_T": aT, "a_C": aC, "n": n, "m": m,
                         "s_C": s_C, "k_T": k_T, "c_slots": c_slots[:m],
                         "cos_C": float(np.mean([cos[vidx[d["input"]]] for d in (demos[s] for s in c_slots[:m])]))
                         if m else np.nan,
                         "cognate": norm(aT)[:3] == norm(aC)[:3],
                         "items": demos + [{"input": z, "output": aT}]})
    return rows, {"n_queries": len(queries), "skipped": skipped}


def cell_x(cf: pd.DataFrame, rC: float, rT: float) -> np.ndarray:
    m, sim, kT, n = (cf[k].to_numpy(float) for k in ("m", "is_sim", "k_T", "n"))
    wC = m * np.where(sim == 1, rC, 1.0)
    wT = kT * rT + (n - m - kT)
    return wC / (wC + wT)


def fit2(cf: pd.DataFrame, Y: np.ndarray):
    """grid least squares for many outcome vectors Y [B, n_cells]; returns rC [B], rT [B], b0 [B], b1 [B]"""
    best = np.full(len(Y), np.inf)
    out = np.zeros((4, len(Y)))
    for rC in R_GRID:
        for rT in R_GRID:
            x = cell_x(cf, rC, rT)
            X = np.stack([np.ones_like(x), x], 1)
            beta = Y @ np.linalg.pinv(X).T                                  # [B, 2]
            sse = ((Y - beta @ X.T) ** 2).sum(1)
            better = sse < best
            best[better] = sse[better]
            out[:, better] = np.stack([np.full(better.sum(), rC), np.full(better.sum(), rT), beta[better, 0], beta[better, 1]])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--pairs", nargs="+", default=["english-french>english-spanish", "english-spanish>english-french"])
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_top", type=int, default=8)
    ap.add_argument("--n_control", type=int, default=5)
    ap.add_argument("--lth_n_shot", type=int, default=10)
    ap.add_argument("--label_heads", nargs="+", default=None,
                    help="override the task-head lists (smoke tests only), e.g. L13H5")
    ap.add_argument("--limit", type=int, default=None, help="queries per direction (smoke test)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--build_only", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=getattr(torch, args.dtype),
                                                 attn_implementation="eager").eval()
    E = model.get_input_embeddings().weight.detach().float()
    main_cells = [(0, "-", 0), (0, "-", 3)] + [(m, s, k) for m in (1, 2, 3) for s in ("SIM", "DIS") for k in (0, 3)]
    rows, info = [], {}
    for pair in args.pairs:
        T, C = pair.split(">")
        for n, cells, d2 in [(10, main_cells + [(2, "DIS2", 0)], 2),
                             (5, [(1, "SIM", 0), (1, "DIS", 0), (0, "-", 0)], 0),
                             (20, [(4, "SIM", 0), (4, "DIS", 0), (0, "-", 0)], 0)]:
            r, i = build(tok, E, T, C, n, cells, args.seed, m_dis2=d2)
            if args.limit:
                keep = sorted({x["query"] for x in r})[:args.limit]
                r = [x for x in r if x["query"] in keep]
            rows += r
            info[f"{pair}/n{n}"] = i | {"n_used": len({x['query'] for x in r})}
    for r in rows:
        p = build_chunk_labeled_prompts(r["items"], tok, r["n"], [r["n"]])[0]
        r["ids"], r["roles"] = p["input_ids"], p["roles"]
        r["out_pos"] = [i for i, ro in enumerate(p["roles"]) if ro == "output" and p["roles"][i - 1] != "output"]
    # checks on the stimuli
    lens = pd.DataFrame([{"d": r["direction"], "q": r["query"], "n": r["n"], "L": len(r["ids"]), "k": len(r["out_pos"])}
                         for r in rows])
    bad_len = int((lens.groupby(["d", "q", "n"]).L.nunique() > 1).sum())
    bad_slots = int((lens.k != lens.n).sum())
    leak = sum(any(norm(d["output"]) in {norm(r["a_T"]), norm(r["a_C"])} or norm(d["input"]) == norm(r["query"])
                   for d in r["items"][:-1]) for r in rows)
    cosr = pd.DataFrame([{"d": r["direction"], "s": r["s_C"], "cos": r["cos_C"]} for r in rows if r["n"] == 10 and r["m"] == 2])
    info["stimulus_checks"] = {"queries_with_unequal_lengths": bad_len, "prompts_with_wrong_slot_count": bad_slots,
                               "prompts_with_leaks": leak,
                               "mean_cos_C": {f"{k[0]}|{k[1]}": round(float(v), 3) for k, v in cosr.groupby(["d", "s"]).cos.mean().items()}}
    print(json.dumps(info, indent=1, default=str), flush=True)
    ex_lines = []
    for r in [x for x in rows if x["n"] == 10 and x["m"] == 2 and x["k_T"] == 3][:6]:
        ex_lines.append(f"{r['direction']} {r['s_C']} | " + " ".join(f"{i['input']}:{i['output']}" for i in r["items"][:-1])
                        + f" | {r['query']} -> T {r['a_T']} / C {r['a_C']}")
    print("\n".join(ex_lines))
    if args.build_only:
        return

    dev = pick_device(args.device)
    model = model.to(dev)
    cfg = model.config
    L, H, dh = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.head_dim
    group = H // cfg.num_key_value_heads
    layers = model.model.layers
    W_U, nw = model.lm_head.weight.float(), model.model.norm.weight.float()
    words = json.load(open(os.path.join("datasets", "dataset_info", "task_relation_dict.json"), encoding="utf-8"))
    wid = lambda ws: sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ws} |
                            {tok(" " + w, add_special_tokens=False)["input_ids"][0] for w in ws})
    tasks = sorted({r["T"] for r in rows} | {r["C"] for r in rows})
    WORDS = {t: torch.tensor(wid(words[t]), device=dev) for t in tasks}
    lab_heads = (sorted({tuple(int(x) for x in h[1:].split("H")) for h in args.label_heads}) if args.label_heads else
                 sorted({tuple(h) for t in tasks for h in task_heads(args.save_root, args.model_name, t, n_shot=args.lth_n_shot)}))
    all_lth = set(lab_heads)
    print("label heads:", [name(h) for h in lab_heads], flush=True)
    enc = lambda w: tok(" " + w, add_special_tokens=False)["input_ids"][0]

    def forward(r, att=False, z_patch=None, swap=None):
        """z_patch {head: z}: set final-position z. swap {head: alpha [seq]}: final-position z of the head rebuilt as
        alpha @ v from this prompt's own values (attention-row swap)."""
        cap, store, hooks = {}, {}, []
        swap = swap or {}
        sw_layers = {l for l, _ in swap}
        for l in sw_layers:
            hooks.append(layers[l].self_attn.v_proj.register_forward_hook(lambda mod, a, o, l=l: store.__setitem__(l, o)))
        for l in sorted({l for l, _ in lab_heads} | sw_layers | {l for l, _ in (z_patch or {})}):
            def pre(mod, a, l=l):
                z = a[0].clone()
                for (hl, h), alpha in swap.items():
                    if hl == l:
                        kv = h // group
                        v = store[l][0, :, kv * dh:(kv + 1) * dh]
                        z[0, -1, h * dh:(h + 1) * dh] = alpha.to(v.device, v.dtype) @ v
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
        out = {"y_ans": float(lp[aC] - lp[aT]), "category": cat, "correct": float(top == aT), "y_lab": float(np.mean(lab)),
               "z_lab": {hd: cap[hd[0]][hd[1] * dh:(hd[1] + 1) * dh].clone() for hd in lab_heads}}
        if att:
            out["A"] = torch.stack([a[0, :, -1].float() for a in o.attentions]).cpu()     # [L, H, seq]
        return out

    # ---- main pass
    res, attC, zcache, t0 = [], [], {}, time.time()
    for i, r in enumerate(rows):
        need_att = r["n"] == 10 and r["m"] == 2 and r["k_T"] == 0 and r["s_C"] in ("SIM", "DIS")
        o = forward(r, att=need_att)
        key = {k: r[k] for k in ("direction", "T", "C", "query", "n", "m", "s_C", "k_T", "cos_C", "cognate")}
        res.append(key | {k: o[k] for k in ("y_ans", "y_lab", "category", "correct")})
        if need_att:
            attC.append(key | {"att": o["A"][:, :, [r["out_pos"][s] for s in r["c_slots"]]].sum(-1).numpy()})
        if r["n"] == 10 and r["m"] == 0 and r["k_T"] == 0:
            zcache[(r["direction"], r["query"])] = o["z_lab"]
        if i % 500 == 0:
            print(f"main {i}/{len(rows)}, {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(res)
    rng = np.random.default_rng(args.seed)
    main = res[(res.n == 10) & (res.s_C != "DIS2")].assign(is_sim=lambda d: (d.s_C == "SIM").astype(int))

    def boot_mean(x):
        x = np.asarray(x, float)
        b = x[rng.integers(0, len(x), (args.n_boot, len(x)))].mean(1)
        return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

    # ---- fits and checks
    fits, checks = [], []
    for dname, d in main.groupby("direction"):
        piv = {c: d.pivot_table(index="query", columns=["m", "s_C", "k_T"], values=c) for c in ("y_ans", "y_lab")}
        keys = piv["y_ans"].columns
        cf = pd.DataFrame([{"m": m, "s_C": s, "k_T": k, "is_sim": int(s == "SIM"), "n": 10} for m, s, k in keys])
        nq = len(piv["y_ans"])
        idx = rng.integers(0, nq, (args.n_boot, nq))
        boots = {}
        for c, lvl in (("y_ans", "answer"), ("y_lab", "label")):
            A = piv[c].to_numpy()
            est = fit2(cf, A.mean(0, keepdims=True))[:, 0]
            bt = fit2(cf, np.stack([A[idx[b]].mean(0) for b in range(args.n_boot)]))
            boots[c] = np.log(bt[:2])
            for j, par in enumerate(("r_C", "r_T")):
                lo, hi = np.percentile(boots[c][j], [2.5, 97.5])
                fits.append({"direction": dname, "level": lvl, "param": par, "r": est[j], "log_r": np.log(est[j]),
                             "ci_low": lo, "ci_high": hi, "b0": est[2], "b1": est[3], "n_queries": nq})
        ans_rC = [f for f in fits if f["direction"] == dname and f["level"] == "answer" and f["param"] == "r_C"][0]
        lab_rC = [f for f in fits if f["direction"] == dname and f["level"] == "label" and f["param"] == "r_C"][0]
        diff = boots["y_ans"][0] - boots["y_lab"][0]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        fits.append({"direction": dname, "level": "answer - label", "param": "r_C",
                     "log_r": ans_rC["log_r"] - lab_rC["log_r"], "ci_low": lo, "ci_high": hi, "n_queries": nq})
        b0 = d[(d.m == 0) & (d.k_T == 0)]
        checks.append({"direction": dname, "check": "M1 accuracy m0 kT0", "value": b0.correct.mean(),
                       "pass": bool(b0.correct.mean() >= 0.6)})
        dis = d[(d.k_T == 0) & (d.s_C.isin(["DIS", "-"]))].pivot_table(index="query", columns="m", values="y_ans")
        slope = np.polyfit([0, 1, 2, 3], dis[[0, 1, 2, 3]].to_numpy().T, 1)[0]
        v, lo, hi = boot_mean(slope)
        checks.append({"direction": dname, "check": "M3 slope of y_ans with m", "value": v, "ci_low": lo, "ci_high": hi, "pass": bool(lo > 0)})
        for sub, dd in (("all", d), ("non-cognate", d[~d.cognate])):
            for m in (1, 2, 3):
                w = dd[(dd.m == m) & (dd.k_T == 0)].pivot_table(index="query", columns="s_C", values=["y_ans", "y_lab"])
                for c in ("y_ans", "y_lab"):
                    v, lo, hi = boot_mean(w[(c, "SIM")] - w[(c, "DIS")])
                    checks.append({"direction": dname, "check": f"delta_sim {c} m={m} ({sub})", "value": v,
                                   "ci_low": lo, "ci_high": hi, "pass": bool(lo > 0)})
        w = d[d.s_C.isin(["DIS", "-"])].pivot_table(index="query", columns=["m", "k_T"], values="y_ans")
        v, lo, hi = boot_mean(np.mean([w[(m, 3)] - w[(m, 0)] for m in (0, 1, 2, 3)], 0))
        checks.append({"direction": dname, "check": "H1T similar-target effect (kT3 - kT0)", "value": v,
                       "ci_low": lo, "ci_high": hi, "pass": bool(hi < 0)})
    m0 = main[(main.m == 0) & (main.k_T == 0)].copy()
    first = tasks[0]
    m0["s"] = np.where(m0["T"] == first, -m0.y_lab, m0.y_lab)          # first-task words minus second-task words
    a, b = m0[m0["T"] == first].s, m0[m0["T"] != first].s
    dprime = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
    checks.append({"direction": "both", "check": f"M2 label d' {first} vs other", "value": dprime, "pass": bool(dprime >= 1.0)})
    fits, checks = pd.DataFrame(fits), pd.DataFrame(checks)

    # ---- H3 (attention-row swap) and label override
    sel_rng = random.Random(f"{args.seed}-split")
    att = pd.DataFrame(attC)
    byq = {(r["direction"], r["query"], r["m"], r["s_C"], r["k_T"]): r for r in rows if r["n"] == 10}
    h3, ov, att_sel = [], [], []
    for dname in sorted(main.direction.unique()):
        qs = sorted(main[main.direction == dname]["query"].unique())
        sel = set(sel_rng.sample(qs, len(qs) // 2))
        a_d = att[(att.direction == dname) & att["query"].isin(sel)]
        eff = np.mean(np.stack(a_d[a_d.s_C == "SIM"].att.tolist()), 0) - np.mean(np.stack(a_d[a_d.s_C == "DIS"].att.tolist()), 0)
        order = [tuple(int(v) for v in x) for x in np.dstack(np.unravel_index(np.argsort(-eff, axis=None), eff.shape))[0]]
        top = order[:args.n_top]
        att_sel += [{"direction": dname, "head": name(h), "att_sim_effect": float(eff[h])} for h in order[:30]]
        groups = [("test", top)]
        per_layer = pd.Series([l for l, _ in top]).value_counts().to_dict()
        for c in range(args.n_control):
            cr = random.Random(f"{args.seed}-{dname}-control{c}")
            ctrl = []
            for l, cnt in sorted(per_layer.items()):
                ctrl += cr.sample([(l, h) for h in range(H) if (l, h) not in set(top) | all_lth], cnt)
            groups.append((f"control{c}", ctrl))
        checked = False
        for q in [q for q in qs if q not in sel]:
            rs, rd, rd2 = byq[(dname, q, 2, "SIM", 0)], byq[(dname, q, 2, "DIS", 0)], byq[(dname, q, 2, "DIS2", 0)]
            if not (len(rs["ids"]) == len(rd["ids"]) == len(rd2["ids"])):
                continue
            os_, od, od2 = forward(rs, att=True), forward(rd, att=True), forward(rd2, att=True)
            if not checked:     # rebuilding z from the prompt's own row must reproduce the baseline
                chk = forward(rs, swap={h: os_["A"][h[0], h[1]] for h in top})
                assert abs(chk["y_ans"] - os_["y_ans"]) < (1e-3 if args.dtype == "float32" else 0.2), "self-swap mismatch"
                checked = True
            for kd, hs in groups:
                s = forward(rs, swap={h: od["A"][h[0], h[1]] for h in hs})
                nl = forward(rd, swap={h: od2["A"][h[0], h[1]] for h in hs})
                h3.append({"direction": dname, "kind": kd, "heads": " ".join(map(name, hs)), "query": q,
                           "y_sim": os_["y_ans"], "y_dis": od["y_ans"], "y_sim_swapped": s["y_ans"],
                           "y_dis_null": nl["y_ans"], "correct_dis": od["correct"], "correct_dis_null": nl["correct"]})
            o = forward(rs, z_patch=zcache[(dname, q)])
            ov.append({"direction": dname, "query": q, "y_sim": os_["y_ans"], "y_patched": o["y_ans"],
                       "y_m0": res[(res.direction == dname) & (res["query"] == q) & (res.n == 10) & (res.m == 0)
                                   & (res.k_T == 0)].y_ans.iloc[0]})
        print(f"H3 {dname}: {time.time() - t0:.0f}s", flush=True)
    h3, ov = pd.DataFrame(h3), pd.DataFrame(ov)
    h3_eff = []
    for (dname, kd), g in h3.groupby(["direction", "kind"]):
        gap, num = (g.y_sim - g.y_dis).to_numpy(), (g.y_sim - g.y_sim_swapped).to_numpy()
        idx = rng.integers(0, len(g), (args.n_boot, len(g)))
        bs = num[idx].mean(1) / gap[idx].mean(1)
        null_abs = float(np.abs(g.y_dis_null - g.y_dis).mean())
        h3_eff.append({"direction": dname, "kind": kd, "heads": g.heads.iloc[0], "n": len(g), "gap": gap.mean(),
                       "share_removed": num.mean() / gap.mean(), "ci_low": np.percentile(bs, 2.5),
                       "ci_high": np.percentile(bs, 97.5), "null_abs_change": null_abs,
                       "null_ratio": null_abs / gap.mean(),
                       "null_d_acc": float((g.correct_dis_null - g.correct_dis).mean())})
    h3_eff = pd.DataFrame(h3_eff)
    for dname in h3_eff.direction.unique():
        e = h3_eff[h3_eff.direction == dname]
        t = e[e.kind == "test"].index[0]
        cmax = e[e.kind != "test"].share_removed.max()
        pre = bool(e.loc[t, "null_ratio"] <= 0.25 and e.loc[t, "null_d_acc"] >= -0.05)
        h3_eff.loc[t, "ctrl_max"] = cmax
        h3_eff.loc[t, "precondition"] = pre
        h3_eff.loc[t, "pass"] = bool(pre and e.loc[t, "share_removed"] >= 0.5 and e.loc[t, "ci_low"] > 0
                                     and e.loc[t, "share_removed"] > cmax)
    ov_sum = []
    for dname, g in ov.groupby("direction"):
        num, den = (g.y_sim - g.y_patched).to_numpy(), (g.y_sim - g.y_m0).to_numpy()
        idx = rng.integers(0, len(g), (args.n_boot, len(g)))
        bs = num[idx].mean(1) / den[idx].mean(1)
        ov_sum.append({"direction": dname, "share_removed": num.mean() / den.mean(), "ci_low": np.percentile(bs, 2.5),
                       "ci_high": np.percentile(bs, 97.5), "n": len(g)})
    ov_sum = pd.DataFrame(ov_sum)

    # ---- shots (RQ4)
    shots = []
    for (dname, n), d in res[(res.s_C.isin(["SIM", "DIS"])) & (res.k_T == 0)].groupby(["direction", "n"]):
        d = d[d.m == {5: 1, 10: 2, 20: 4}[n]]
        w = d.pivot_table(index="query", columns="s_C", values=["y_ans", "y_lab"])
        for c in ("y_ans", "y_lab"):
            v, lo, hi = boot_mean((w[(c, "SIM")] - w[(c, "DIS")]).dropna())
            shots.append({"direction": dname, "n": n, "measure": c, "delta_sim": v, "ci_low": lo, "ci_high": hi, "n_queries": len(w)})
    shots = pd.DataFrame(shots)

    save = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks", "exemplar_icl_v2" + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(save, exist_ok=True)
    res.to_csv(os.path.join(save, "per_prompt.csv"), index=False)
    res.groupby(["direction", "n", "m", "s_C", "k_T"]).agg(
        y_ans=("y_ans", "mean"), y_lab=("y_lab", "mean"), accuracy=("correct", "mean"),
        conflict=("category", lambda c: (c == "conflict").mean()), copy=("category", lambda c: (c == "copy").mean()),
        cos_C=("cos_C", "mean"), n_prompts=("query", "size")).reset_index().to_csv(os.path.join(save, "cells.csv"), index=False)
    for nm, df in [("fits", fits), ("checks", checks), ("h3_per_prompt", h3), ("h3", h3_eff), ("override", ov_sum),
                   ("shots", shots), ("attention_selection", pd.DataFrame(att_sel))]:
        df.to_csv(os.path.join(save, f"{nm}.csv"), index=False)
    open(os.path.join(save, "examples.txt"), "w", encoding="utf-8").write("\n".join(ex_lines) + "\n")
    json.dump({"predictions": "notes/exemplar_v2_predictions.md", "pairs": args.pairs, "seed": args.seed,
               "dtype": args.dtype, "device": str(dev), "limit": args.limit, "label_heads": [name(h) for h in lab_heads], "label_heads_override": bool(args.label_heads),
               "info": info, "n_top": args.n_top, "n_control": args.n_control, "n_boot": args.n_boot},
              open(os.path.join(save, "run_info.json"), "w"), indent=2, default=str)
    pd.set_option("display.width", 240)
    for nm, df in [("checks", checks), ("fits", fits), ("H3", h3_eff.drop(columns="heads")), ("label override", ov_sum), ("shots", shots)]:
        print(f"\n{nm}\n", df.round(3).to_string(index=False))
    print(f"saved to {save}")


if __name__ == "__main__":
    main()
