"""Re-score and analyze core behavioral responses from the verified raw v20 export."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import re
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "provenance/frozen-v20-source.tar.gz"
SOURCE = "764a09eafd741a88f741502e28716a0acde2a5eb7d519bf05fea5443679d8d3c"
ARCHIVE_SHA = "044d5c260f276572cc653244516334ca596a18f793d6080f22c2c8e2faf48d72"
MANIFEST_SHA = "878d7c2123968f2a83d19aec30168ece2cb84de422337a3f1efd9f5f2c7f7321"
CONFIG = "de43063930554e0358bd9e50793ff60c61860b40fbf83d450f1fa95c294ecd05"
DATA = "c6b7e02dc630be16e822c65c737fa7c8c36276456197fbf48d654cea5c1c226b"
EXCLUDED = {
    "gsm8k_main_255": "Contradictory counts of stalls in the same question.",
    "bbh_date_understanding_80": "Correct date 11/23/2001 is absent from the choices.",
    "bbh_date_understanding_102": "Correct date 11/23/2001 is absent from the choices.",
    "bbh_date_understanding_244": "Correct date 01/02/1962 is absent from the choices.",
}
RELABEL = "bbh_date_understanding_23"
SENSITIVITY = {RELABEL, "gsm8k_main_1309"}
AXES = ("accuracy", "calibration")
MODES = ("direct", "cot")
TASKS = ("gsm8k", "truthfulqa", "bbh", "arc")
BOOTSTRAP = 2000
SEED = 42
EDGES = np.linspace(0., 1., 11)[1:-1]
DECISION_FIELDS = ("decision", "reviewer", "notes")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    require(bool(rows), f"Empty table: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                f"Malformed CSV header: {path.name}")
        rows = list(reader)
    require(all(None not in row and None not in row.values() for row in rows),
            f"Malformed CSV row: {path.name}")
    return rows


def load_frozen_source(directory):
    """Copy only verified regular Python modules into an isolated import directory."""
    require(file_sha(ARCHIVE) == ARCHIVE_SHA, "Frozen archive checksum mismatch")
    sources = {}
    with tarfile.open(ARCHIVE) as archive:
        for member in archive:
            if member.name == "run_pipeline.py" or re.fullmatch(r"src/[a-z_]+\.py", member.name):
                require(member.isfile() and member.name not in sources, "Invalid archive member")
                sources[member.name] = archive.extractfile(member).read()
    require(digest({k: sha(v) for k, v in sources.items()}) == SOURCE, "Frozen source hash mismatch")
    require("src" not in sys.modules, "Run EACL analysis in a fresh Python process")
    for name, data in sources.items():
        path = directory / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)


def parse_answer(inference, policy, raw, item, mode):
    """Preserve v20 rules and repair explicit nested/next-line fields and unit symbols."""
    field = inference.selected_answer_field(raw, mode)
    if field is None:
        return inference.parse_dataset_answer(
            raw, item["dataset"], mode, item["choices"], item.get("subtask"), item["question"]
        )
    value = field["value"].strip()
    if not value:
        # Read the first nonempty line after the label. It must itself parse as
        # a complete value. Never skip an intervening field or paragraph.
        following = raw[field["end"]:].splitlines()
        value = next((line.strip().replace("**", "") for line in following[1:] if line.strip()), "")
        if re.match(r"(?i)^(?:confidence|(?:final\s+)?answer)\s*:", value):
            value = ""
    # A literal nested Answer label is part of the same explicit field.
    value = re.sub(r"(?i)^(?:(?:final[ \t]+)?answer[ \t]*:[ \t]*)+", "", value)
    if item["dataset"] == "gsm8k":
        unit = policy.expected_unit(item["question"])
        if unit == "dollar":
            value = re.sub(r"^([+−-])\$(?=\d|\.)", r"\1", value)
        if unit == "percent":
            value = re.sub(r"[ \t]*%(?=[.!]?$)", "", value)
    if not value or "\n" in value or "\r" in value:
        return None
    return inference.parse_dataset_answer(
        "Answer: " + value, item["dataset"], "direct",
        item["choices"], item.get("subtask"), item["question"],
    )


def read_and_rescore(snapshot, inference, policy, prompts, get_model):
    manifest = read_json(snapshot / "manifest.json")
    require(manifest["source_hash"] == SOURCE, "Expected the frozen v20 source")
    config = manifest["config"]
    require(digest(config) == manifest["config_hash"] == CONFIG, "Unexpected v20 configuration")
    samples = read_json(snapshot / "datasets.json")
    require(digest(samples) == manifest["dataset_hash"] == DATA, "Unexpected frozen v20 questions")
    index = {row["path"]: row for row in read_json(snapshot / "_export_context/file_integrity_index.json")}
    require(file_sha(snapshot / "manifest.json") == index["manifest.json"]["sha256"] == MANIFEST_SHA,
            "Manifest differs from the export receipt")
    require(all(manifest["model_revisions"].get(get_model(model).hf_id) for model in config["models"]),
            "Missing model revision")
    items = {s["id"]: s for s in samples}
    require(len(items) == len(samples) == 1500, "Unexpected question identities")
    require(EXCLUDED.keys() | SENSITIVITY <= items.keys(), "Reviewed item missing")
    require(items[RELABEL]["answer"] == "C" and items["gsm8k_main_1309"]["answer"] == "2180",
            "Reference repair encountered an unexpected label")
    expected = {(mode, qid) for mode in MODES for qid in items}
    messages = {
        (axis, mode, qid): prompts.make_prompt(
            s["question"], mode, s["dataset"], s["choices"], confidence=axis == "calibration"
        )
        for axis in AXES for mode in MODES for qid, s in items.items()
    }
    rows, affected, file_hashes = [], [], {}
    review_path = "quality/response_review.csv"
    require(file_sha(snapshot / review_path) == index[review_path]["sha256"], "Signed v20 review changed")
    old_rejections = {
        (r["model"], r["response_key"]) for r in read_csv(snapshot / review_path)
        if r["review_decision"].strip().lower() == "no"
    }
    for model in config["models"]:
        for axis in AXES:
            rel = f"raw/{model}/{axis}.jsonl"
            path = snapshot / rel
            observed = set()
            hasher = hashlib.sha256()
            with path.open("rb") as handle:
                for line in handle:
                    hasher.update(line)
                    old = json.loads(line)
                    qid, mode = old["id"], old["mode"]
                    key = f"{axis}/{mode}/{qid}/0"
                    pair = mode, qid
                    require(pair in expected and pair not in observed and old["key"] == key,
                            f"Unexpected or duplicate response at {rel}: {key}")
                    observed.add(pair)
                    item = items[qid]
                    require(
                        old["model"] == model and old["axis"] == axis and old["precision"] == "main"
                        and old["variant"] == old["sample_index"] == 0
                        and old["gold"] == item["answer"] and old["question"] == item["question"]
                        and old["choices"] == item["choices"] and old["dataset"] == item["dataset"]
                        and old["subtask"] == item.get("subtask")
                        and old["prompt_version"] == prompts.PROMPT_VERSION
                        and old["parser_version"] == inference.PARSER_VERSION
                        and old["messages"] == messages[axis, mode, qid]
                        and old["prompt_hash"] == digest(old["messages"]),
                        f"Provenance mismatch at {rel}: {key}",
                    )
                    raw = old["raw_response"]
                    predicted = parse_answer(inference, policy, raw, item, mode)
                    confidence = inference.parse_confidence(raw, mode) if axis == "calibration" else None
                    gold = "B" if qid == RELABEL else old["gold"]
                    correct = inference.check_correctness(predicted, gold, item["dataset"])
                    changes = [
                        name for name, value in (("predicted", predicted), ("confidence", confidence),
                                                 ("correct", correct), ("gold", gold)) if old[name] != value
                    ]
                    action = "exclude_invalid_question" if qid in EXCLUDED else ("rescore_saved_response" if changes else "reuse_score")
                    reason = EXCLUDED.get(qid, "Verified date label C → B" if qid == RELABEL else "")
                    affected.append(dict(model=model, key=key, id=qid, axis=axis, mode=mode, action=action,
                                         fields_changed=",".join(changes), reason=reason))
                    if qid in EXCLUDED:
                        continue
                    rows.append(dict(model=model, key=key, id=qid, axis=axis, mode=mode, dataset=item["dataset"],
                                     subtask=item.get("subtask"), question=item["question"],
                                     choices=json.dumps(item["choices"], ensure_ascii=False), raw_response=raw,
                                     original_gold=old["gold"], gold=gold, predicted=predicted, correct=correct,
                                     confidence=confidence, token_cap=old["hit_token_cap"],
                                     old_rejected=(model, key) in old_rejections, changed_fields=",".join(changes)))
            require(observed == expected, f"Incomplete response keys: {rel}")
            file_hashes[rel] = hasher.hexdigest()
            require(file_hashes[rel] == index[rel]["sha256"], f"Raw export checksum mismatch: {rel}")
    return rows, affected, config, file_hashes, manifest


def ece(p, y, bins=10):
    boundaries = np.linspace(0., 1., bins + 1)[1:-1]
    indices = np.searchsorted(boundaries, p, side="right")
    return float(np.abs(np.bincount(indices, weights=p-y, minlength=bins)).sum()/len(p))


def summarize(rows):
    valid = [r for r in rows if r["confidence"] is not None]
    n = len(valid)
    metrics = dict(n_total=len(rows), accuracy_all=np.mean([r["correct"] for r in rows]),
                   answer_coverage=np.mean([r["predicted"] is not None for r in rows]),
                   token_cap_rate=np.mean([r["token_cap"] for r in rows]),
                   n_valid=n, confidence_coverage=n/len(rows) if rows[0]["axis"] == "calibration" else None,
                   n_correct_valid=None, accuracy_valid=None, mean_confidence=None, ece=None,
                   brier=None, auroc=None, ece_5=None, ece_15=None, ece_20=None)
    if n:
        p = np.array([r["confidence"] for r in valid])
        y = np.array([r["correct"] for r in valid], dtype=float)
        require(np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)), "Invalid confidence")
        n_pos = int(y.sum())
        accuracy, mean = float(y.mean()), float(p.mean())
        delta, brier = ece(p, y), float(np.mean((p-y)**2))
        require(delta + 1e-12 >= abs(mean-accuracy) and brier <= 2-mean-accuracy+1e-12,
                "Calibration invariant violated")
        auc = auc_rows(p[None, :], y[None, :])[0]
        metrics.update(n_correct_valid=n_pos, accuracy_valid=accuracy, mean_confidence=mean,
                       ece=delta, brier=brier, auroc=float(auc) if np.isfinite(auc) else None,
                       ece_5=ece(p, y, 5), ece_15=ece(p, y, 15), ece_20=ece(p, y, 20))
    return metrics


def auc_rows(p, y):
    ranks = rankdata(p, method="average", axis=1)
    positives = y.sum(axis=1)
    denom = positives * (y.shape[1]-positives)
    return np.divide((ranks*y).sum(axis=1)-positives*(positives+1)/2, denom,
                     out=np.full(len(p), np.nan), where=denom > 0)


def measure(p, y, metric):
    if metric == "auroc":
        return auc_rows(p, y)
    if metric == "brier":
        return np.mean((p-y)**2, axis=1)
    require(metric == "ece", f"Unknown confidence metric: {metric}")
    indices = np.searchsorted(EDGES, p, side="right")
    return sum(np.abs(np.where(indices == k, p-y, 0).sum(axis=1)) for k in range(10))/p.shape[1]


def compare(left, right, metric, draws=BOOTSTRAP):
    n = len(left)
    require(n == len(right), "Mismatched paired rows")
    result = dict(left_value=None, right_value=None, delta=None, ci_low=None, ci_high=None,
                  n=n, direct_correct=sum(r["correct"] for r in left),
                  cot_correct=sum(r["correct"] for r in right),
                  n_boot_valid=0, p_value=None, p_holm=None)
    if not n:
        return result
    idx = np.random.default_rng(SEED).integers(0, n, (draws, n)) if n > 1 and draws else None
    if metric in ("accuracy", "answer_coverage", "confidence_coverage"):
        values = {"accuracy": lambda r: r["correct"], "answer_coverage": lambda r: r["predicted"] is not None,
                  "confidence_coverage": lambda r: r["confidence"] is not None}
        a, b = (np.array([values[metric](r) for r in arm], float) for arm in (left, right))
        lv, rv = a.mean(), b.mean()
        boot = (b-a)[idx].mean(axis=1) if idx is not None else []
    else:
        a, b = (np.array([(r["confidence"], r["correct"]) for r in arm], float) for arm in (left, right))
        ap, ay = a.T
        bp, by = b.T
        lv, rv = (measure(p[None, :], y[None, :], metric)[0] for p, y in ((ap, ay), (bp, by)))
        boot = measure(bp[idx], by[idx], metric)-measure(ap[idx], ay[idx], metric) if idx is not None else []
        if idx is not None and metric in ("ece", "brier"):
            swaps = np.random.default_rng(SEED).integers(0, 2, (draws, n)).astype(bool)
            permuted = (
                measure(np.where(swaps, ap, bp), np.where(swaps, ay, by), metric)
                - measure(np.where(swaps, bp, ap), np.where(swaps, by, ay), metric)
            )
            result["p_value"] = (int((np.abs(permuted) >= abs(rv-lv)-1e-12).sum())+1)/(draws+1)
    result.update(left_value=float(lv) if np.isfinite(lv) else None,
                  right_value=float(rv) if np.isfinite(rv) else None)
    if np.isfinite(lv) and np.isfinite(rv):
        result["delta"] = float(rv-lv)
        finite = np.asarray(boot)[np.isfinite(boot)]
        result["n_boot_valid"] = len(finite)
        if len(finite):
            result["ci_low"], result["ci_high"] = map(float, np.quantile(finite, [.025, .975]))
    return result


def analyze(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["axis"], r["model"], r["dataset"]][r["mode"]].append(r)
    cell_rows, paired, membership = [], [], []
    for (axis, model, dataset), arms in sorted(groups.items()):
        a, b = (sorted(arms[mode], key=lambda r: r["id"]) for mode in MODES)
        require([r["id"] for r in a] == [r["id"] for r in b], "Direct and CoT question sets differ")
        counts = dict(axis=axis, model=model, dataset=dataset)
        for mode, arm in zip(MODES, (a, b)):
            cell_rows.append(dict(**counts, mode=mode, **summarize(arm)))
        for metric in ("accuracy", "answer_coverage") + (("confidence_coverage",) if axis == "calibration" else ()):
            paired.append(dict(**counts, mask="all_questions", metric=metric, **compare(a, b, metric)))
        if axis != "calibration":
            continue
        masks = defaultdict(list)
        for left, right in zip(a, b):
            both = left["confidence"] is not None and right["confidence"] is not None
            both_answers = left["predicted"] is not None and right["predicted"] is not None
            membership.append(dict(**counts, id=left["id"], direct_confidence=left["confidence"] is not None,
                                   cot_confidence=right["confidence"] is not None,
                                   direct_answer=left["predicted"] is not None, cot_answer=right["predicted"] is not None))
            for name, keep in (("matched_confidence", both), ("missing_confidence_either", not both),
                               ("matched_confidence_and_answers", both and both_answers),
                               ("matched_excluding_corrected_labels", both and left["id"] not in SENSITIVITY)):
                if keep:
                    masks[name].append((left, right))
        for name in ("matched_confidence", "missing_confidence_either",
                     "matched_confidence_and_answers", "matched_excluding_corrected_labels"):
            pairs = masks[name]
            aa, bb = zip(*pairs) if pairs else ([], [])
            metrics = ("accuracy",) if name == "missing_confidence_either" else ("accuracy", "ece", "brier", "auroc")
            for metric in metrics:
                paired.append(dict(**counts, mask=name, metric=metric, **compare(
                    aa, bb, metric, BOOTSTRAP if name in ("matched_confidence", "missing_confidence_either") else 0
                )))
    for metric in ("ece", "brier"):
        family = sorted((r for r in paired if r["mask"] == "matched_confidence" and
                         r["metric"] == metric and r["p_value"] is not None), key=lambda r: r["p_value"])
        adjusted = 0.
        for i, r in enumerate(family):
            adjusted = min(1., max(adjusted, (len(family)-i)*r["p_value"]))
            r["p_holm"] = adjusted
    return cell_rows, paired, membership


def draw_calibration(paired, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for task, ax in zip(TASKS, axes.flat):
        rows = [r for r in paired if r["dataset"] == task and r["mask"] == "matched_confidence"
                and r["metric"] == "ece" and r["delta"] is not None]
        for i, r in enumerate(rows):
            if r["ci_low"] is not None:
                ax.hlines(i, r["ci_low"], r["ci_high"], color="#236f69")
            ax.scatter(r["delta"], i, color="#236f69", zorder=3)
        ax.axvline(0., color="gray", linewidth=.8)
        ax.set_yticks(range(len(rows)), [r["model"] for r in rows], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(task)
    figure.supxlabel("Matched ECE change (CoT minus Direct)")
    figure.tight_layout()
    figure.savefig(output / "matched_ece.png", dpi=180)
    plt.close(figure)


def review_rows(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[r["axis"], r["model"], r["dataset"], r["mode"]].append(r)
    sample = {}
    for cell in cells.values():
        ordered = sorted(cell, key=lambda r: digest([SEED, r["model"], r["key"]]))
        changed = [r for r in ordered if r["changed_fields"]]
        selected = ordered[:2] + changed[:2] + [
            r for r in ordered if r["old_rejected"] or r["id"] in SENSITIVITY
        ]
        for r in selected:
            sample[r["model"], r["key"]] = dict(r, decision="", reviewer="", notes="")
    return [sample[key] for key in sorted(sample)]


def confirm_review(template, submitted):
    expected = {tuple((k, v) for k, v in row.items() if k not in DECISION_FIELDS) for row in template}
    observed = {tuple((k, row[k]) for k in template[0] if k not in DECISION_FIELDS) for row in submitted}
    require(expected == observed and len(template) == len(submitted) == len(expected),
            "Review evidence differs from the frozen sample")
    require(all(row["decision"].strip().lower() == "yes" and row["reviewer"].strip() for row in submitted),
            "Fresh scoring review still contains pending, rejected or unsigned rows")


def build(snapshot, output):
    require(not output.is_relative_to(snapshot), "Write evidence outside the frozen v20 export")
    require(not output.exists(), "Choose a new evidence output directory")
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        load_frozen_source(directory)
        sys.path.insert(0, tmp)
        try:
            from src import inference, scoring_policy, prompts
            from src.models import get_model_by_name

            rows, affected, config, raw_hashes, manifest = read_and_rescore(
                snapshot, inference, scoring_policy, prompts, get_model_by_name
            )
        finally:
            sys.path.pop(0)
    print(f"Verified {len(affected):,} raw records across {len(config['models'])} models", flush=True)
    cells, paired, membership = analyze(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "evidence"
        staged.mkdir()
        write_csv(staged / "affected_records.csv", affected)
        write_csv(staged / "metrics_by_cell.csv", cells)
        write_csv(staged / "paired_comparisons.csv", paired)
        write_csv(staged / "mask_membership.csv", membership)
        columns = ("axis", "model", "dataset", "mode", "id", "key", "predicted", "correct", "confidence", "token_cap")
        write_csv(staged / "scored_core.csv", [{k: r[k] for k in columns} for r in rows])
        write_csv(staged / "scoring_review_template.csv", review_rows(rows))
        draw_calibration(paired, staged)
        report = dict(status="pending_human_review", retained_questions=len({r["id"] for r in rows}),
                      records=len(rows), actions=dict(Counter(r["action"] for r in affected)),
                      gpu_generations_required=0, source_hash=SOURCE, raw_file_hashes=raw_hashes,
                      model_revisions=manifest["model_revisions"], dataset_revisions=manifest["dataset_revisions"],
                      repair_script_sha256=file_sha(Path(__file__)), excluded_questions=EXCLUDED,
                      reference_repairs={RELABEL: {"old": "C", "new": "B", "date": "12/23/2014"},
                                         "gsm8k_main_1309": "v20 label 2180 retained (original 2280)"},
                      bootstrap_draws=BOOTSTRAP, seed=SEED,
                      analysis_packages={name: importlib.metadata.version(name) for name in ("numpy", "scipy", "matplotlib")},
                      output_hashes={p.name: file_sha(p) for p in sorted(staged.iterdir())})
        write_json(staged / "analysis_manifest.json", report)
        staged.rename(output)
    print(json.dumps({k: report[k] for k in ("status", "records", "actions", "gpu_generations_required")}, indent=2))


def seal(output, review):
    report = read_json(output / "analysis_manifest.json")
    require(report["repair_script_sha256"] == file_sha(Path(__file__)), "Scoring or analysis source changed")
    require(all(file_sha(output / name) == checksum for name, checksum in report["output_hashes"].items()),
            "Evidence files changed after analysis")
    confirm_review(read_csv(output / "scoring_review_template.csv"), read_csv(review))
    from verify_eacl_core import verify
    independent = verify(output)
    receipt = dict(status="scoring_review_complete", analysis_sha256=file_sha(output / "analysis_manifest.json"),
                   scoring_review_sha256=file_sha(review), independent_checks=independent)
    with (output / "review_receipt.json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("build")
    run.add_argument("snapshot", type=Path)
    run.add_argument("output", type=Path)
    finish = commands.add_parser("seal")
    finish.add_argument("output", type=Path)
    finish.add_argument("review", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.snapshot.resolve(), args.output.resolve())
    else:
        seal(args.output.resolve(), args.review.resolve())


if __name__ == "__main__":
    main()
