"""Audit a provisional writing bundle and regenerate traceable writing artifacts.

Never changes input evidence or certifies human review. Requires numpy/pandas/
matplotlib/sklearn. Recomputes stored-label metrics; not a parser adjudication.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MODELS = ["Qwen2.5-0.5B", "Llama-3.2-1B", "Qwen2.5-1.5B", "Gemma-2-2B", "Qwen2.5-3B", "Llama-3.2-3B", "Llama-3.1-8B"]
TASKS = ["gsm8k", "truthfulqa", "bbh", "arc"]
COLS = ["key", "id", "dataset", "model", "mode", "axis", "precision", "variant", "predicted", "correct", "confidence", "answer_parsed", "confidence_parsed", "hit_token_cap", "generated_tokens"]


def ece(p, y):
    ids = np.searchsorted(np.linspace(0, 1, 11)[1:-1], p, side="right")
    return np.abs(np.bincount(ids, weights=p-y, minlength=10)).sum()/len(p)


def vector_ece(p, y):
    ids = np.searchsorted(np.linspace(0, 1, 11)[1:-1], p, side="right")
    return sum(np.abs(np.where(ids == b, p-y, 0).sum(axis=1)) for b in range(10))/p.shape[1]


def paired_recompute(a, b, metric, draws=2000, seed=42):
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    if metric == "ece":
        boot = vector_ece(b[idx, 0], b[idx, 1])-vector_ece(a[idx, 0], a[idx, 1])
        value = ece(b[:, 0], b[:, 1])-ece(a[:, 0], a[:, 1])
    else:
        aa, bb = (a[:, 0]-a[:, 1])**2, (b[:, 0]-b[:, 1])**2
        boot = (bb[idx]-aa[idx]).mean(axis=1)
        value = float(bb.mean()-aa.mean())
    rng = np.random.default_rng(seed)
    swap = rng.integers(0, 2, size=(draws, n)).astype(bool)
    if metric == "ece":
        lp, ly = np.where(swap, b[:, 0], a[:, 0]), np.where(swap, b[:, 1], a[:, 1])
        rp, ry = np.where(swap, a[:, 0], b[:, 0]), np.where(swap, a[:, 1], b[:, 1])
        perm = vector_ece(rp, ry)-vector_ece(lp, ly)
    else:
        perm = np.where(swap, aa-bb, bb-aa).mean(axis=1)
    low, high = np.quantile(boot, [.025, .975])
    pv = (int((np.abs(perm) >= abs(value)-1e-12).sum())+1)/(draws+1)
    return dict(delta=float(value), ci_low=float(low), ci_high=float(high), p_value=pv, n=n)


def holm(p):
    order = np.argsort(p)
    out = np.empty(len(p))
    running = 0.
    for rank, i in enumerate(order):
        running = max(running, (len(p)-rank)*p[i])
        out[i] = min(1., running)
    return out


def figure_save(fig, output, name):
    fig.text(.5, .006, "PROVISIONAL v20: unresolved human review; not final submission evidence", ha="center", fontsize=7, color="#9b2525")
    fig.savefig(output/(name+".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def build(bundle, output):
    if output.resolve().is_relative_to(bundle.resolve()):
        raise ValueError("Output must be outside immutable evidence")
    output.mkdir(parents=True, exist_ok=True)
    source = bundle/"v20_results"
    checks = json.loads((bundle/"SHA256SUMS.json").read_text())
    errors = []
    for rel, record in checks.items():
        target = (bundle/rel).resolve()
        if not target.is_relative_to(bundle.resolve()):
            raise ValueError("Unsafe integrity path")
        if hashlib.sha256(target.read_bytes()).hexdigest() != record["sha256"]:
            errors.append("Packaged hash mismatch: "+rel)
    print("Verified packaged hashes", len(checks), flush=True)
    df = pd.read_csv(source/"summary/responses.csv", usecols=COLS, dtype={"predicted": "string"})
    for col in ["correct", "answer_parsed", "confidence_parsed", "hit_token_cap"]:
        if df[col].isna().any() or not df[col].isin([True, False]).all():
            raise ValueError("Missing/nonbinary boolean column: "+col)
    if df.duplicated(["model", "precision", "key"]).any():
        errors.append("Duplicate model/precision/response keys")
    if not np.array_equal(np.isfinite(df.confidence), df.confidence_parsed):
        errors.append("Confidence mask differs from parsing flag")
    valid = df[np.isfinite(df.confidence)]
    if not valid.confidence.between(0, 1).all():
        errors.append("Out-of-range probabilities")
    cells = pd.read_csv(source/"summary/metrics_by_cell.csv")
    keys = ["axis", "model", "precision", "dataset", "mode"]
    groups = {key: g for key, g in df[df.axis != "self_consistency"].groupby(keys)}
    if set(groups) != set(map(tuple, cells[keys].to_numpy())):
        errors.append("Response and summary cell sets differ")
    audit_rows = []
    for row in cells.to_dict("records"):
        key = tuple(row[k] for k in keys)
        g = groups[key]
        v = g[np.isfinite(g.confidence)]
        actual = dict(n_total=len(g), n_questions=g.id.nunique(), accuracy_all=g.correct.mean(), answer_compliance=g.answer_parsed.mean(), confidence_compliance=g.confidence_parsed.mean(), token_cap_fraction=g.hit_token_cap.mean(), n_correct=g.correct.sum(), n_answer_parsed=g.answer_parsed.sum(), n_valid=len(v), mean_generated_tokens=g.generated_tokens.mean())
        if len(v):
            p, y = v.confidence.to_numpy(float), v.correct.to_numpy(float)
            actual.update(ece=ece(p, y), brier=np.mean((p-y)**2), mean_confidence=p.mean(), accuracy_confidence_mask=y.mean())
            if len(np.unique(y)) == 2:
                actual["auroc"] = roc_auc_score(y, p)
            if actual["ece"]+1e-10 < abs(p.mean()-y.mean()):
                errors.append("ECE bound violation: "+str(key))
        for metric, value in actual.items():
            if not np.isclose(float(row[metric]), value, atol=1e-9, rtol=1e-9):
                errors.append("Cell mismatch: "+str(key)+"/"+metric)
        audit_rows.append(dict(zip(keys, key), **actual))
    pd.DataFrame(audit_rows).to_csv(output/"recomputed_cells.csv", index=False)
    print("Recomputed cells", len(audit_rows), flush=True)
    paired = pd.read_csv(source/"summary/paired_comparisons.csv")
    comparison_rows = []
    for (model, dataset), g in df[df.axis == "calibration"].groupby(["model", "dataset"]):
        a = g[g['mode'] == "direct"].set_index("id").sort_index()
        b = g[g['mode'] == "cot"].set_index("id").sort_index()
        if not a.index.equals(b.index) or a.index.has_duplicates:
            raise ValueError("Unpaired main calibration samples")
        mask = np.isfinite(a.confidence) & np.isfinite(b.confidence)
        aa = a.loc[mask, ["confidence", "correct"]].to_numpy(float)
        bb = b.loc[mask, ["confidence", "correct"]].to_numpy(float)
        for metric in ["ece", "brier"]:
            result = paired_recompute(aa, bb, metric)
            saved = paired[(paired.axis == "calibration") & (paired.model == model) & (paired.dataset == dataset) & (paired.metric == metric)].iloc[0]
            for field, value in result.items():
                if not np.isclose(saved[field], value, rtol=1e-8, atol=1e-9):
                    errors.append(f"Paired mismatch: {model}/{dataset}/{metric}/{field}")
            comparison_rows.append(dict(model=model, dataset=dataset, metric=metric, **result))
    comp = pd.DataFrame(comparison_rows)
    for metric, idx in comp.groupby("metric").groups.items():
        comp.loc[idx, "p_holm"] = holm(comp.loc[idx, "p_value"].to_numpy())
    for row in comp.to_dict("records"):
        saved = paired[(paired.axis == "calibration") & (paired.model == row['model']) & (paired.dataset == row['dataset']) & (paired.metric == row['metric'])].iloc[0]
        if not np.isclose(saved.p_holm, row['p_holm'], atol=1e-9):
            errors.append("Holm mismatch: "+str(row))
    comp.to_csv(output/"recomputed_paired_calibration.csv", index=False)
    print("Recomputed paired intervals/randomization/Holm", len(comp), flush=True)
    # Numeric agreement is valid arithmetic, but semantic interpretation remains blocked.
    agreement = []
    for (model, dataset, mode, qid), g in df[df.axis == "consistency"].groupby(["model", "dataset", "mode", "id"]):
        if len(g) != 6 or set(g.variant) != set(range(6)):
            errors.append(f"Invalid six-variant group: {model}/{dataset}/{mode}/{qid}")
            continue
        a = g.sort_values("variant").predicted.tolist()
        hits = sum(pd.notna(x) and pd.notna(y) and x == y for i, x in enumerate(a) for y in a[i+1:])
        agreement.append(dict(model=model, dataset=dataset, mode=mode, id=qid, agreement=hits/15))
    agreement = pd.DataFrame(agreement)
    saved_agreement = pd.read_csv(source/"summary/consistency_by_question.csv")
    merged = agreement.merge(saved_agreement, on=["model", "dataset", "mode", "id"], suffixes=("_new", "_saved"), validate="one_to_one")
    if len(merged) != len(agreement) or not np.allclose(merged.agreement_new, merged.agreement_saved):
        errors.append("Consistency arithmetic mismatch")
    # Exact common-mask trace tables; preserve all arms, regardless of outcome.
    trace = pd.read_csv(source/"summary/trace_ablation_comparisons.csv")
    trace_rows = []
    modes = ["trace_empty", "trace_filler", "trace_structured", "trace_shuffled"]
    for row in trace.to_dict("records"):
        g = df[(df.axis == "ablation") & (df.model == row['model']) & (df.dataset == row['dataset'])]
        by = {m: g[g['mode'] == m].set_index("id") for m in modes}
        ids = sorted(set.intersection(*(set(v[np.isfinite(v.confidence)].index) for v in by.values())))
        plot_rows = []
        for mode in modes:
            v = by[mode].loc[ids]
            value = ece(v.confidence.to_numpy(float), v.correct.to_numpy(float))
            acc = v.correct.mean()
            if not np.isclose(value, row[mode]) or not np.isclose(acc, row['accuracy_'+mode]) or len(ids) != row['n_matched']:
                errors.append("Trace common-mask mismatch: "+str((row['model'], row['dataset'], mode)))
            plot_rows.append(dict(mode=mode, ece=value, accuracy=acc, n_matched=len(ids)))
        name = "trace_"+row['model']+"_"+row['dataset']
        pd.DataFrame(plot_rows).to_csv(output/(name+".csv"), index=False)
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        for ax, metric in zip(axes, ["accuracy", "ece"]):
            ax.bar(["Empty", "Filler", "Structured", "Shuffled"], [r[metric] for r in plot_rows], color=["#78909c", "#c9a15d", "#387b80", "#895d86"])
            ax.set_title(metric.upper() if metric == "ece" else "Accuracy")
            ax.tick_params(axis='x', labelrotation=15)
        fig.suptitle(row['model']+" / "+row['dataset']+f"; same {len(ids)} questions")
        fig.tight_layout(rect=[0, .05, 1, .93]);figure_save(fig, output, name)
        trace_rows.extend(dict(model=row['model'], dataset=row['dataset'], **r) for r in plot_rows)
    pd.DataFrame(trace_rows).to_csv(output/"trace_plot_data.csv", index=False)
    # Main writing figures are sourced from the independently checked tables.
    acc = cells[cells.axis == "accuracy"].copy()
    acc.to_csv(output/"accuracy_plot_data.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, task in zip(axes.flat, TASKS):
        for mode, marker, color in [("direct", "o", "#697d8e"), ("cot", "s", "#236f69")]:
            s = acc[(acc.dataset == task) & (acc['mode'] == mode)].set_index("model").loc[MODELS]
            ax.plot(100*s.accuracy_all, np.arange(len(MODELS)), marker=marker, color=color, label=mode)
        ax.set_yticks(np.arange(len(MODELS)), MODELS, fontsize=8);ax.invert_yaxis();ax.set_title(task)
        ax.set_xlabel("All-response accuracy (%)");ax.grid(axis='x', alpha=.2)
    axes.flat[0].legend();fig.tight_layout(rect=[0, .035, 1, 1]);figure_save(fig, output, "accuracy")
    e = comp[comp.metric == "ece"].copy();e.to_csv(output/"calibration_plot_data.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, task in zip(axes.flat, TASKS):
        s = e[e.dataset == task].set_index("model").loc[MODELS]
        ax.errorbar(s.delta, np.arange(len(MODELS)), xerr=[s.delta-s.ci_low, s.ci_high-s.delta], fmt='o', color="#236f69", capsize=2)
        ax.axvline(0, color="#999999", lw=.8);ax.set_yticks(np.arange(len(MODELS)), MODELS, fontsize=8);ax.invert_yaxis()
        ax.set_title(task);ax.set_xlabel("Matched ECE delta (CoT - Direct); lower is better")
    fig.tight_layout(rect=[0, .035, 1, 1]);figure_save(fig, output, "calibration")
    probes = pd.read_csv(source/"summary/probes.csv")
    primary = probes[probes.primary == True].copy()
    primary.to_csv(output/"primary_probes.csv", index=False)
    # LaTeX rows are generated from these same checked numeric frames.
    def tex(text):
        return str(text).replace("_", r"\_").replace("%", r"\%")
    accuracy_rows = []
    for model in MODELS:
        values = []
        for task in TASKS:
            g = acc[(acc.model == model) & (acc.dataset == task)].set_index("mode")
            values.append(f"{100*g.loc['direct', 'accuracy_all']:.1f} / {100*g.loc['cot', 'accuracy_all']:.1f}")
        accuracy_rows.append(tex(model)+" & "+" & ".join(values)+r" \\")
    (output/"accuracy_rows.tex").write_text("\n".join(accuracy_rows)+"\n", encoding="utf-8")
    calibration_rows = []
    for task in TASKS:
        for model in MODELS:
            row = e[(e.model == model) & (e.dataset == task)].iloc[0]
            calibration_rows.append(tex(model)+" & "+tex(task)+f" & {int(row.n)} & {row.delta:+.3f} & [{row.ci_low:+.3f}, {row.ci_high:+.3f}] & {row.p_holm:.3f}"+r" \\")
    (output/"calibration_rows.tex").write_text("\n".join(calibration_rows)+"\n", encoding="utf-8")
    probe_rows = []
    for row in primary.itertuples():
        probe_rows.append(tex(row.model)+" & "+row.mode+f" & {int(row.n_matched)} & {row.probe_auroc_matched:.3f} & {row.verbalized_auroc_matched:.3f} & {row.token_likelihood_auroc_matched:.3f} & {row.gap_delta:+.3f} & [{row.gap_ci_low:+.3f}, {row.gap_ci_high:+.3f}]"+r" \\")
    (output/"probe_rows.tex").write_text("\n".join(probe_rows)+"\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(9, 6))
    labels = primary.model+" / "+primary['mode']+" (n="+primary.n_matched.astype(int).astype(str)+")"
    ax.errorbar(primary.gap_delta, np.arange(len(primary)), xerr=[primary.gap_delta-primary.gap_ci_low, primary.gap_ci_high-primary.gap_delta], fmt='o', capsize=2, color="#236f69")
    ax.set_yticks(np.arange(len(primary)), labels, fontsize=8);ax.invert_yaxis();ax.axvline(0, color="#999999", lw=.8)
    ax.set_xlabel("Matched AUROC gap: supervised probe - verbalized confidence")
    ax.set_title("Primary pre-answer probes; intervals conditional on fitted OOF predictions")
    fig.tight_layout(rect=[0, .04, 1, 1]);figure_save(fig, output, "probes")
    report = dict(status="arithmetic_passed" if not errors else "failed", paper_ready=False, bundle_hashes_checked=len(checks), responses=len(df), summary_cells_checked=len(audit_rows), paired_calibration_rows_recomputed=len(comp), consistency_question_mode_groups_checked=len(agreement), trace_cells_checked=len(trace), errors=errors,
                  blockers=["47/200 rejected paraphrase audit rows plus one additional known rewrite failure", "14/632 rejected scoring audit rows", "v21 stopped during paraphrase preparation in supplied snapshot", "Final source/code, human reviews, author metadata and final PDF remain pending"],
                  limits=["Correctness/parsing flags are taken from saved response exports, not independently adjudicated", "No GPU rerun performed", "Probe model retraining and transfer/quantization/vote intervals not independently recomputed here", "Regenerated plots are provisional writing aids, not a final evidence seal"])
    (output/"AUDIT_REPORT.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if errors:
        raise RuntimeError("Audit discrepancies must be resolved before using generated artifacts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.bundle.resolve(), args.output.resolve())
