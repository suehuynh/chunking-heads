"""
Statistics pass: bootstrap 95% intervals for the paper's main numbers, from the runs' per-prompt files.
Resampling is over prompts (queries), paired across conditions of the same run, percentile intervals.

Tables (output/<model>/across_tasks/stats/):
    cue_behaviour.csv     cue 2x2 accuracy per task x cell; capture = acc(A-R+) - acc(A+R+), paired by query
    lesion_effects.csv    cross-task lesions: effect = mean control accuracy - lesion accuracy (= the lesion's drop
                          beyond the controls' mean drop; positive = hurts), raw and normalised by clean accuracy;
                          plus the same on log p(answer)
    lesion_m3.csv         Spearman rho of each lesion's normalised effect with M3 (shuffled / clean accuracy) over
                          tasks, with the exact permutation p-value (all orderings of the tasks)
    report_dd.csv         report double dissociation: change beyond controls (lesion - mean control; negative =
                          falls) in accuracy and in the calibrated task-option score (mean over questions), per
                          task x format x lesion, raw and relative to baseline
    self_report.csv       self-report v2: calibrated hit rate per task x condition x format (mean over questions)
The link test's intervals are already in report_head_link_*/link.csv and are not recomputed.

Usage:
    python src/stats_pass.py
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

from route_utils import model_dir


def boot(stat, n: int, n_boot: int, rng) -> tuple[float, float, float]:
    """stat(index array) -> float; returns (estimate, lo, hi)"""
    est = stat(np.arange(n))
    bs = np.array([stat(rng.integers(0, n, n)) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return est, lo, hi


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = pd.Series(a).rank().values, pd.Series(b).rank().values
    return float(np.corrcoef(ra, rb)[0, 1])


def cue_behaviour(base, n_boot, rng) -> pd.DataFrame:
    p = pd.read_csv(os.path.join(base, "cue_2x2", "per_prompt.csv"))
    rows = []
    for task, d in p.groupby("task"):
        w = d.pivot_table(index="query", columns="cell", values="correct").dropna()
        x = w.to_numpy()
        cols = list(w.columns)
        for j, c in enumerate(cols):
            e, lo, hi = boot(lambda i: x[i, j].mean(), len(x), n_boot, rng)
            rows.append({"task": task, "measure": f"accuracy {c}", "estimate": e, "ci_low": lo, "ci_high": hi, "n": len(x)})
        a, b = cols.index("A-R+"), cols.index("A+R+")
        e, lo, hi = boot(lambda i: x[i, a].mean() - x[i, b].mean(), len(x), n_boot, rng)
        rows.append({"task": task, "measure": "capture (A-R+ minus A+R+)", "estimate": e, "ci_low": lo, "ci_high": hi, "n": len(x)})
    return pd.DataFrame(rows)


def lesion_effects(base, n_boot, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_csv(os.path.join(base, "route_lesion", "per_prompt.csv"))
    rows = []
    for (task, lesion), d in p[p.lesion != "none"].groupby(["task", "lesion"]):
        group = d.group.iloc[0]
        clean = p[(p.task == task) & (p.lesion == "none")].set_index("prompt")
        for m in ["correct", "logp"]:
            test = d[d.kind == "test"].set_index("prompt")[m]
            ctrl = d[d.kind != "test"].pivot_table(index="prompt", columns="kind", values=m).mean(axis=1)
            idx = test.index.intersection(ctrl.index)
            t, c, b = test.loc[idx].to_numpy(), ctrl.loc[idx].to_numpy(), clean.loc[idx, m].to_numpy()
            e, lo, hi = boot(lambda i: c[i].mean() - t[i].mean(), len(idx), n_boot, rng)
            row = {"task": task, "group": group, "lesion": lesion, "measure": "accuracy" if m == "correct" else "log p(answer)",
                   "effect": e, "ci_low": lo, "ci_high": hi, "n": len(idx)}
            if m == "correct":
                ne, nlo, nhi = boot(lambda i: (c[i].mean() - t[i].mean()) / b[i].mean() if b[i].mean() else np.nan,
                                    len(idx), n_boot, rng)
                row.update({"norm_effect": ne, "norm_ci_low": nlo, "norm_ci_high": nhi, "clean": b.mean()})
            rows.append(row)
    eff = pd.DataFrame(rows)
    # M3 from the self-report v2 run (chat): accuracy with shuffled pairs / clean accuracy
    s = pd.read_csv(os.path.join(base, "self_report_v2", "summary.csv"))
    s = s[s.format == "chat"].pivot_table(index="task", columns="condition", values="accuracy")
    m3 = (s["shuffled_pairs"] / s["clean"]).rename("m3")
    acc = eff[eff.measure == "accuracy"].pivot_table(index="task", columns="lesion", values="norm_effect").join(m3, how="inner")
    rows = []
    for lesion in [c for c in acc.columns if c != "m3"]:
        x, y = acc[lesion].to_numpy(), acc["m3"].to_numpy()
        rho = spearman(x, y)
        perms = [spearman(x, np.array(q)) for q in itertools.permutations(y)]
        p_two = float(np.mean(np.abs(perms) >= abs(rho) - 1e-12))
        rows.append({"lesion": lesion, "spearman_rho": rho, "p_permutation_two_sided": p_two, "n_tasks": len(x),
                     "tasks": " ".join(acc.index)})
    return eff, pd.DataFrame(rows)


def report_dd(base, n_boot, rng) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(os.path.join(base, "report_ablation_dd_*", "per_prompt.csv"))):
        p = pd.read_csv(f)
        # one value per prompt x condition: correct is per prompt; the report averages the two questions
        p = p.groupby(["task", "group", "kind", "format", "prompt"], as_index=False).agg(correct=("correct", "mean"),
                                                                                       cal_task=("cal_task", "mean"))
        for (task, fmt), d in p.groupby(["task", "format"]):
            none = d[d.group == "none"].set_index("prompt")
            for lesion in [g for g in d.group.unique() if g != "none"]:
                dl = d[d.group == lesion]
                for m in ["correct", "cal_task"]:
                    test = dl[dl.kind == "test"].set_index("prompt")[m]
                    ctrl = dl[dl.kind != "test"].pivot_table(index="prompt", columns="kind", values=m).mean(axis=1)
                    idx = test.index.intersection(ctrl.index)
                    t, c, b = test.loc[idx].to_numpy(), ctrl.loc[idx].to_numpy(), none.loc[idx, m].to_numpy()
                    e, lo, hi = boot(lambda i: t[i].mean() - c[i].mean(), len(idx), n_boot, rng)
                    re, rlo, rhi = boot(lambda i: (t[i].mean() - c[i].mean()) / b[i].mean(), len(idx), n_boot, rng)
                    rows.append({"task": task, "format": fmt, "lesion": lesion,
                                 "measure": "accuracy" if m == "correct" else "report (calibrated task score)",
                                 "baseline": b.mean(), "change_beyond_controls": e, "ci_low": lo, "ci_high": hi,
                                 "rel_change": re, "rel_ci_low": rlo, "rel_ci_high": rhi, "n": len(idx)})
    return pd.DataFrame(rows)


def self_report(base, n_boot, rng) -> pd.DataFrame:
    p = pd.read_csv(os.path.join(base, "self_report_v2", "per_prompt.csv"))
    p = p.groupby(["task", "condition", "format", "prompt"], as_index=False).hit_cal.mean()
    rows = []
    for (task, cond, fmt), d in p.groupby(["task", "condition", "format"]):
        x = d.hit_cal.to_numpy()
        e, lo, hi = boot(lambda i: x[i].mean(), len(x), n_boot, rng)
        rows.append({"task": task, "condition": cond, "format": fmt, "hit_cal": e, "ci_low": lo, "ci_high": hi, "n": len(x)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()
    base = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks")
    out = os.path.join(base, "stats")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    tables = {"cue_behaviour": cue_behaviour(base, args.n_boot, rng)}
    tables["lesion_effects"], tables["lesion_m3"] = lesion_effects(base, args.n_boot, rng)
    tables["report_dd"] = report_dd(base, args.n_boot, rng)
    tables["self_report"] = self_report(base, args.n_boot, rng)
    for name, t in tables.items():
        t.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    json.dump({"n_boot": args.n_boot, "seed": args.seed, "interval": "percentile 95%, resampling prompts",
               "report_dd_tasks": sorted(tables["report_dd"].task.unique().tolist()) if len(tables["report_dd"]) else []},
              open(os.path.join(out, "run_info.json"), "w"), indent=2)
    print(f"saved {', '.join(tables)} to {out}")


if __name__ == "__main__":
    main()
