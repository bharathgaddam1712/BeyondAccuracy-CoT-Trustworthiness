"""Read-only independent audit of an exported results snapshot (standard library).

Exit 0: checked arithmetic passes and no known review blockers.
Exit 1: integrity/arithmetic failure. Exit 2: human/final readiness incomplete.
This is an independent diagnostic, not a replacement for canonical validation.
"""
import argparse
import bisect
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import tarfile


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def compute_metrics(pairs):
    if not pairs:
        raise ValueError("Empty confidence sample")
    totals = [0.0] * 10
    # Match the declared linspace boundaries, including their FP representation.
    edges = [i * (1.0 / 10) for i in range(1, 10)]
    for p, y in pairs:
        if not math.isfinite(p) or not 0 <= p <= 1 or y not in (0, 1):
            raise ValueError("Invalid probability or correctness label")
        totals[bisect.bisect_right(edges, p)] += p - y
    n = len(pairs)
    return {
        "n_valid": n,
        "mean_confidence": sum(p for p, _ in pairs) / n,
        "accuracy_confidence_mask": sum(y for _, y in pairs) / n,
        "brier": sum((p - y) ** 2 for p, y in pairs) / n,
        "ece": sum(abs(x) for x in totals) / n,
    }


def audit(root):
    errors, blockers, notes = [], [], []
    validation = json.loads((root / "validation.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if validation.get("status") != "passed" or validation.get("errors"):
        errors.append("Canonical validation does not pass")
    if validation.get("paper_ready") is not True:
        blockers.append("Canonical paper_ready flag is false or absent")
    sealed = validation.get("artifacts", {}).get("sha256", {})
    if not sealed:
        blockers.append("No sealed artifact hash inventory")
    for relative, expected in sealed.items():
        target = (root / relative).resolve()
        if not target.is_relative_to(root.resolve()):
            errors.append(f"Unsafe artifact path: {relative}")
        elif not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            errors.append(f"Artifact missing/hash mismatch: {relative}")
    source_archive = root / "_export_context/frozen-source.tar.gz"
    source_match = None
    if source_archive.exists():
        with tarfile.open(source_archive) as archive:
            names = ["run_pipeline.py"] + sorted(
                n for n in archive.getnames()
                if n.startswith("src/") and n.endswith(".py") and "/" not in n[4:]
            )
            source_files = {
                n: hashlib.sha256(archive.extractfile(n).read()).hexdigest() for n in names
            }
        actual = hashlib.sha256(json.dumps(source_files, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        source_match = actual == manifest["source_hash"]
        if not source_match:
            errors.append("Frozen source differs from manifest source hash")
    else:
        blockers.append("Frozen source archive unavailable for independent verification")
    rows = read_csv(root / "summary/metrics_by_cell.csv")
    summary = {}
    for row in rows:
        if row["axis"] == "calibration" and row["precision"] == "main":
            key = row["model"], row["dataset"], row["mode"]
            if key in summary:
                errors.append(f"Duplicate calibration summary: {key}")
            summary[key] = row
    groups, counts = collections.defaultdict(list), collections.Counter()
    raw_rows = ones = 0
    for path in sorted((root / "raw").glob("*/calibration.jsonl")):
        keys = set()
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["key"] in keys:
                    errors.append(f"Duplicate response key in {path.parent.name}: {row['key']}")
                keys.add(row["key"])
                key = row["model"], row["dataset"], row["mode"]
                counts[key] += 1
                raw_rows += 1
                if row["confidence_parsed"]:
                    y = row["correct"]
                    if y not in (True, False, 0, 1):
                        raise ValueError("Nonbinary stored correctness")
                    p = float(row["confidence"])
                    groups[key].append((p, int(y)))
                    ones += p == 1.0
    if set(counts) != set(summary):
        errors.append("Raw and summary calibration cells differ")
    for key, row in summary.items():
        if counts[key] != int(row["n_total"]):
            errors.append(f"Response count mismatch: {key}")
        if not groups[key]:
            blockers.append(f"No parsed confidence in cell: {key}")
            continue
        actual = compute_metrics(groups[key])
        for metric, value in actual.items():
            if not math.isclose(float(row[metric]), value, abs_tol=1e-9, rel_tol=1e-9):
                errors.append(f"Metric mismatch {key}: {metric}")
        if actual["ece"] + 1e-9 < abs(actual["mean_confidence"] - actual["accuracy_confidence_mask"]):
            errors.append(f"ECE lower-bound violation: {key}")
        if actual["brier"] > 2 - actual["accuracy_confidence_mask"] - actual["mean_confidence"] + 1e-9:
            errors.append(f"Brier upper-bound violation: {key}")
    reviews = {}
    for relative, decision in [
        ("paraphrase_human_audit.csv", "human_equivalent"),
        ("quality/response_review.csv", "review_decision"),
    ]:
        path = root / relative
        if not path.exists():
            blockers.append(f"Review file missing: {relative}")
            continue
        reviewed = read_csv(path)
        values = collections.Counter(row.get(decision, "").strip().lower() for row in reviewed)
        reviews[relative] = dict(n=len(reviewed), decisions=dict(values))
        if not reviewed or values.get("yes", 0) != len(reviewed):
            blockers.append(f"Review incomplete or rejected: {relative}")
        if any(not row.get("reviewer", "").strip() for row in reviewed):
            blockers.append(f"Unnamed reviewer: {relative}")
    notes.append("Metrics use stored correctness labels; this audit does not independently adjudicate every answer.")
    notes.append("All experiment families, CI recomputation, semantic fidelity and figure interpretation need additional review.")
    notes.append("Successful hash checks establish unchanged bytes, not scientific validity.")
    return dict(
        snapshot=root.name, source_hash_match=source_match,
        checked_artifact_hashes=len(sealed), calibration_raw_rows=raw_rows,
        calibration_cells=len(summary), confidence_one_rows=ones,
        reviews=reviews, errors=errors, blockers=blockers, notes=notes,
        scope="Independent calibration/integrity and review-status diagnostic only",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root, output = args.snapshot.resolve(), args.output.resolve()
    if output.is_relative_to(root):
        parser.error("Write the audit outside the immutable snapshot")
    result = audit(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result["errors"] else 2 if result["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
