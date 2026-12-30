"""
Per-prompt link between the self-report and the task heads, on the cue 2x2 prompts (predictions:
notes/report_link_predictions.md).

Joins, per (task, cell, query):
    head score    each LTH's task-term score at the final position (cue_2x2.py per_head.csv: max task-term logit
                  minus the mean logit, decoded from the head's output)
    report        the calibrated score of the task's option (self_report_v2.py cue_* conditions, per_prompt.csv:
                  cal_<option>), averaged over the questions, per format
    correct       the model's answer on the few-shot prompt (cue_2x2.py per_prompt.csv)
The cells shift all three together, so every association is computed **within cell**: each measure is centred on
its (task, cell) mean before pooling the four cells. Reported per task and head:
    r_head          Pearson r(head score, report), within cell
    r_head_partial  the same after regressing out correct (within cell): does the report follow the head beyond
                    whether the model gets the answer right?
    r_correct       r(correct, report), within cell: does the report follow success?
    control_mean / control_max   r_head_partial of the matched random non-LTH heads (cue_2x2.py --n_control), the
                    null: a task head counts only if its r_head_partial exceeds every control's (above_controls)
95% intervals by bootstrap over queries (the same queries in every cell).

Usage:
    python src/report_head_link.py --cue_tag controls --report_tag cue100
Outputs: output/<model>/across_tasks/report_head_link[_tag]/{link.csv, joined.csv, run_info.json}
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from route_utils import model_dir

TASK_LABEL = {"next_item": "next", "prev_item": "previous", "present-past": "past", "antonym": "opposite"}


def resid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    if np.std(x) == 0:
        return y
    b = np.polyfit(x, y, 1)
    return y - np.polyval(b, x)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan


def stats(h: np.ndarray, r: np.ndarray, c: np.ndarray) -> dict:
    """h, r, c: [n_queries, n_cells] head score, report, correct. Centre each cell (column), then pool."""
    h, r, c = (x - x.mean(0, keepdims=True) for x in (h, r, c))
    h, r, c = h.ravel(), r.ravel(), c.ravel()
    return {"r_head": corr(h, r), "r_head_partial": corr(resid(h, c), resid(r, c)), "r_correct": corr(c, r)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--cue_tag", default="controls", help="cue_2x2 run tag (the rerun with control heads)")
    ap.add_argument("--report_tag", default="cue100", help="self_report_v2 run tag")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_root", default="output")
    args = ap.parse_args()

    base = os.path.join(model_dir(args.save_root, args.model_name), "across_tasks")
    cue_dir = os.path.join(base, "cue_2x2" + (f"_{args.cue_tag}" if args.cue_tag else ""))
    rep_dir = os.path.join(base, f"self_report_v2_{args.report_tag}")
    heads = pd.read_csv(os.path.join(cue_dir, "per_head.csv"))
    beh = pd.read_csv(os.path.join(cue_dir, "per_prompt.csv"))[["task", "cell", "query", "correct"]]
    rep = pd.read_csv(os.path.join(rep_dir, "per_prompt.csv"))
    rep = rep[rep.condition.str.startswith("cue_")].copy()
    rep["cell"] = rep.condition.str[len("cue_"):]
    rep["report"] = [r[f"cal_{TASK_LABEL[r.task]}"] for _, r in rep.iterrows()]
    rep = rep.groupby(["task", "cell", "query", "format"], as_index=False).report.mean()   # mean over questions

    j = heads.rename(columns={"score": "head_score"}).merge(beh, on=["task", "cell", "query"]).merge(
        rep, on=["task", "cell", "query"])
    n_q = j.groupby("task")["query"].nunique().to_dict()
    print("queries matched per task:", n_q)
    assert len(j), "no matching (task, cell, query) rows: were both runs on the same queries?"

    rng = np.random.default_rng(args.seed)
    rows = []
    for (task, head, kind, fmt), d in j.groupby(["task", "head", "kind", "format"]):
        w = {m: d.pivot_table(index="query", columns="cell", values=m) for m in ("head_score", "report", "correct")}
        keep = w["head_score"].dropna().index.intersection(w["report"].dropna().index)
        h, r, c = (w[m].loc[keep].to_numpy() for m in ("head_score", "report", "correct"))
        st = stats(h, r, c)
        boots = {k: [] for k in st}
        for _ in range(args.n_boot):
            i = rng.integers(0, len(keep), len(keep))
            for k, v in stats(h[i], r[i], c[i]).items():
                boots[k].append(v)
        row = {"task": task, "head": head, "kind": kind, "format": fmt, "n_queries": len(keep),
               "clean_naming": d[d.cell == "A+R+"].naming.mean()}
        for k, v in st.items():
            row[k] = v
            row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile(boots[k], [2.5, 97.5])
        rows.append(row)
    out = pd.DataFrame(rows)
    # null: the same correlation for the matched control heads (kind "control") of the same task and format
    ctrl = out[out.kind == "control"].groupby(["task", "format"]).r_head_partial
    out = out.merge(ctrl.mean().rename("control_mean").reset_index(), on=["task", "format"], how="left")
    out = out.merge(ctrl.max().rename("control_max").reset_index(), on=["task", "format"], how="left")
    out = out.merge(ctrl.size().rename("n_control").reset_index(), on=["task", "format"], how="left")
    out["above_controls"] = out.r_head_partial > out.control_max
    out = out.sort_values(["format", "task", "kind", "clean_naming"], ascending=[True, True, True, False])
    save = os.path.join(base, "report_head_link" + (f"_{args.report_tag}" if args.report_tag else ""))
    os.makedirs(save, exist_ok=True)
    out.to_csv(os.path.join(save, "link.csv"), index=False)
    j.to_csv(os.path.join(save, "joined.csv"), index=False)
    json.dump({"cue_dir": cue_dir, "report_dir": rep_dir, "n_boot": args.n_boot, "queries_per_task": n_q,
               "report": "calibrated score of the task option, mean over questions", "within": "cell-centred",
               "predictions": "notes/report_link_predictions.md"},
              open(os.path.join(save, "run_info.json"), "w"), indent=2)
    pd.set_option("display.width", 240)
    cols = ["format", "task", "head", "kind", "clean_naming", "r_head", "r_head_lo", "r_head_hi", "r_head_partial",
            "r_head_partial_lo", "r_head_partial_hi", "control_mean", "control_max", "above_controls", "r_correct"]
    print(out[cols].round(2).to_string(index=False))
    print(f"\nsaved to {save}")


if __name__ == "__main__":
    main()
