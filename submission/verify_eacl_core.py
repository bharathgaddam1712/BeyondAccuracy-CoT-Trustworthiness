"""Independent verification of EACL evidence from the exported scored responses."""

import argparse
import bisect
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def equals(stored, value, where):
    if value is None:
        check(stored == "", f"Expected an undefined value: {where}")
    else:
        check(stored != "" and math.isclose(float(stored), value, abs_tol=1e-10),
              f"Numerical mismatch: {where}")


def average(values):
    return sum(values)/len(values) if values else None


def metric(rows, key, bins=10):
    if not rows:
        return None
    if key == "accuracy":
        return average([r["y"] for r in rows])
    if key == "answer_coverage":
        return average([bool(r["predicted"]) for r in rows])
    if key == "confidence_coverage":
        return average([r["p"] is not None for r in rows])
    p, y = zip(*[(r["p"], r["y"]) for r in rows])
    if key == "brier":
        return brier_score_loss(y, p)
    if key == "auroc":
        return roc_auc_score(y, p) if len(set(y)) == 2 else None
    check(key == "ece", f"Unknown metric {key}")
    edges = [k*(1./bins) for k in range(1, bins)]
    totals = [0.] * bins
    for a, b in zip(p, y):
        totals[bisect.bisect_right(edges, a)] += a-b
    return sum(map(abs, totals))/len(p)


def verify(output):
    manifest = json.loads((output / "analysis_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["output_hashes"].items():
        with (output / name).open("rb") as stream:
            check(hashlib.file_digest(stream, "sha256").hexdigest() == digest, f"Invalid artifact hash {name}")
    scored = read(output / "scored_core.csv")
    inventory = read(output / "affected_records.csv")
    check(len(inventory) == 42000 and len({(r["model"], r["key"]) for r in inventory}) == 42000,
          "Unexpected response inventory")
    kept = {(r["model"], r["key"]) for r in inventory if r["action"] != "exclude_invalid_question"}
    check(len(scored) == len(kept) == manifest["records"] == 41888, "Unexpected retained response count")
    check({(r["model"], r["key"]) for r in scored} == kept, "Scored and retained identities differ")
    groups = defaultdict(dict)
    for r in scored:
        check(r["correct"] in ("True", "False") and r["token_cap"] in ("True", "False"), "Invalid Boolean")
        r["y"] = int(r["correct"] == "True")
        r["p"] = float(r["confidence"]) if r["confidence"] else None
        check(r["p"] is None or 0 <= r["p"] <= 1, "Invalid probability")
        check(r["predicted"] or not r["y"], "An unparsed answer received credit")
        cell = tuple(r[k] for k in ("axis", "model", "dataset", "mode"))
        check(r["id"] not in groups[cell], f"Duplicate item in {cell}")
        groups[cell][r["id"]] = r
    seen_cells = set()
    for row in read(output / "metrics_by_cell.csv"):
        key = tuple(row[k] for k in ("axis", "model", "dataset", "mode"))
        check(key not in seen_cells, f"Duplicate summary cell {key}")
        seen_cells.add(key)
        rows = list(groups[key].values())
        valid = [r for r in rows if r["p"] is not None]
        expected = {
            "n_total": len(rows), "n_valid": len(valid), "accuracy_all": metric(rows, "accuracy"),
            "answer_coverage": metric(rows, "answer_coverage"),
            "token_cap_rate": average([int(r["token_cap"] == "True") for r in rows]),
            "confidence_coverage": metric(rows, "confidence_coverage") if key[0] == "calibration" else None,
            "n_correct_valid": sum(r["y"] for r in valid) if valid else None,
            "accuracy_valid": metric(valid, "accuracy"), "mean_confidence": average([r["p"] for r in valid]),
        }
        expected.update({k: metric(valid, k) for k in ("ece", "brier", "auroc")})
        expected.update({f"ece_{n}": metric(valid, "ece", n) for n in (5, 15, 20)})
        for col, value in expected.items():
            equals(row[col], value, (key, col))
    check(seen_cells == groups.keys() and len(seen_cells) == 112, "Missing summary cells")

    pairs = {}
    expected_mask_rows = set()
    for axis, model, task, mode in groups:
        if mode != "direct":
            continue
        key = axis, model, task
        a, b = groups[key+("direct",)], groups[key+("cot",)]
        check(a.keys() == b.keys(), "Modality question IDs differ")
        pair = [(a[i], b[i]) for i in sorted(a)]
        pairs[key+("all_questions",)] = pair
        if axis == "calibration":
            valid = [(l, r) for l, r in pair if l["p"] is not None and r["p"] is not None]
            pairs[key+("matched_confidence",)] = valid
            pairs[key+("missing_confidence_either",)] = [(l, r) for l, r in pair if l["p"] is None or r["p"] is None]
            pairs[key+("matched_confidence_and_answers",)] = [(l, r) for l, r in valid if l["predicted"] and r["predicted"]]
            pairs[key+("matched_excluding_corrected_labels",)] = [
                (l, r) for l, r in valid if l["id"] not in {"bbh_date_understanding_23", "gsm8k_main_1309"}
            ]
            expected_mask_rows.update(
                (axis, model, task, l["id"], str(l["p"] is not None), str(r["p"] is not None),
                 str(bool(l["predicted"])), str(bool(r["predicted"]))) for l, r in pair
            )
    mask_rows = [tuple(r.values()) for r in read(output / "mask_membership.csv")]
    check(len(mask_rows) == len(expected_mask_rows) and set(mask_rows) == expected_mask_rows,
          "Saved mask membership differs from scores")
    expected_pairs = set()
    for key in pairs:
        axis, _, _, mask = key
        if mask == "all_questions":
            metrics = {"accuracy", "answer_coverage"}
            if axis == "calibration":
                metrics.add("confidence_coverage")
        else:
            metrics = {"accuracy"} if mask == "missing_confidence_either" else {"accuracy", "ece", "brier", "auroc"}
        expected_pairs.update(key+(m,) for m in metrics)
    seen, checked_bootstrap = set(), 0
    families = defaultdict(list)
    for row in read(output / "paired_comparisons.csv"):
        key = tuple(row[k] for k in ("axis", "model", "dataset", "mask"))
        name = row["metric"]
        check(key+(name,) not in seen, "Duplicate paired results")
        seen.add(key+(name,))
        pair = pairs[key]
        a, b = map(list, zip(*pair)) if pair else ([], [])
        lv, rv = metric(a, name), metric(b, name)
        change = rv-lv if lv is not None and rv is not None else None
        for col, value in (("n", len(pair)), ("left_value", lv), ("right_value", rv), ("delta", change),
                           ("direct_correct", sum(r["y"] for r in a)), ("cot_correct", sum(r["y"] for r in b))):
            equals(row[col], value, (key, name, col))
        if row["p_value"]:
            families[name].append(row)
        # Account for the exact PRNG stream with a scalar implementation, including
        # the two model/task comparisons most relevant to the proposed narrative.
        if key[1] == "Llama-3.2-1B" and key[2] in ("gsm8k", "arc") and key[3] == "matched_confidence":
            rng = np.random.default_rng(manifest["seed"])
            draws = manifest["bootstrap_draws"]
            n = len(pair)
            deltas = []
            for _ in range(draws):
                indices = rng.choice(n, n, replace=True)
                x = metric([a[i] for i in indices], name)
                y = metric([b[i] for i in indices], name)
                if x is not None and y is not None:
                    deltas.append(y-x)
            equals(row["n_boot_valid"], len(deltas), (key, name, "bootstrap count"))
            for col, value in zip(("ci_low", "ci_high"), np.quantile(deltas, [.025, .975])):
                equals(row[col], value, (key, name, col))
            if name in ("ece", "brier"):
                rng = np.random.default_rng(manifest["seed"])
                exceed = 0
                for _ in range(draws):
                    swap = rng.integers(0, 2, n)
                    x = metric([b[i] if swap[i] else a[i] for i in range(n)], name)
                    y = metric([a[i] if swap[i] else b[i] for i in range(n)], name)
                    exceed += abs(y-x) >= abs(change)-1e-12
                equals(row["p_value"], (1+exceed)/(1+draws), (key, name, "permutation test"))
            checked_bootstrap += 1
    check(seen == expected_pairs, "Incomplete paired comparisons")
    for name, family in families.items():
        values = sorted(family, key=lambda r: float(r["p_value"]))
        running = 0.
        for i, r in enumerate(values):
            running = max(running, (len(values)-i)*float(r["p_value"]))
            equals(r["p_holm"], min(running, 1.), name)
    return {"scored_responses": len(scored), "condition_cells": len(seen_cells),
            "paired_estimates": len(seen), "mask_memberships": len(mask_rows),
            "bootstrap_checks": checked_bootstrap}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(verify(parser.parse_args().output), indent=2))
