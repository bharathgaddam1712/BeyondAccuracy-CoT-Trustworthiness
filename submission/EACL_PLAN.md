# EACL 2027 Student Research Workshop

Use the direct archival research-paper route. The first author must be a student, and all authors need an OpenReview account. The official deadline is December 15, 2026, at 11:59 p.m. AoE (December 16 at 5:29 p.m. IST). Aim to submit December 12 IST. Use the anonymous ACL template with up to eight content pages plus references and follow the current author instructions for limitations and supplementary materials. [Official call](https://2027.eacl.org/calls/srw/) · [OpenReview](https://openreview.net/group?id=eacl.org/EACL/2027/SRW)

## Scientific scope

Working title **When Does Chain-of-Thought Improve Confidence Calibration in Small Language Models?**

Study the same seven checkpoints, Direct and CoT, and the retained fixed benchmark questions. Keep operational accuracy, answer and confidence coverage, Brier score, expected calibration error with ten bins, and correctness AUROC. State the denominator in every table. Show accuracy within the confidence prompt before discussing its relationship with calibration. Report AUROC with class counts and coverage, since discrimination and calibration quantify different properties.

Use the matched confidence intersection for paired ECE, Brier and AUROC. Report differences as CoT minus Direct. Pair bootstrap draws by question across conditions. Use pointwise 95% percentile intervals, with Holm adjustment for the 28 primary comparisons in each of the ECE and Brier permutation test families. The permutation test uses within-question exchangeability. Interpret the intervals as uncertainty over questions for these fixed models. Include answer-coverage sensitivity, accuracy outside the matched confidence subset, ECE bin-count sensitivity, and label-repair sensitivity. The BBH estimates are pooled across the retained subset of three subtasks. Separate task and model results precede aggregate interpretation.

Leave consistency, probes, trace interventions, quantization and sampled voting outside the empirical claims of this submission. The previous design and outputs remain historical evidence. Treat the four defective item exclusions as a post-audit protocol change. Apply them uniformly, document their defects and report the retained counts of 499 GSM8K, 500 TruthfulQA, 297 BBH and 200 ARC questions. Keep the reviewed GSM8K label correction already in v20 and correct the BBH date label from C to B. Show sensitivity excluding both label-corrected questions. The following estimates use the archived prompts and original generated text. No model training or generation is required for this scope.

## Run and verify

Use the **full raw export directory** with the v20 manifest, datasets, raw JSONL files, signed scoring review and export integrity index. The smaller writing ZIP lacks required raw files. Python 3.11 or 3.12 and the project's pinned scientific Python packages are sufficient. In an existing scientific Python environment, run from the repository root:

    python -m pytest -q
    python submission/eacl_core.py build /path/to/full/v20-export /path/to/new-eacl-evidence
    python submission/verify_eacl_core.py /path/to/new-eacl-evidence

The analysis reads checked v20 source and prompt definitions from the frozen archive. It validates the source, manifest, dataset, exact scheduled response identities, reconstructed prompt contents and raw file checksums. The new parser rules apply uniformly to the retained responses. Generated tables, the matched ECE plot, mask membership, score export and review template share a single analysis manifest. The independent check reconstructs the masks, all point estimates, class counts, and selected resampling streams from the score export. The GitHub runtime's older full launcher and the isolated server v21 controller are distinct pipelines.

Copy the frozen scoring review template and have the team inspect the actual prompt question, choices, response, parsed answer, reference and confidence. Fill only the decision, reviewer and notes columns. Cover the fixed samples per cell, parser changes, corrected labels and previously rejected core cases. Record an incorrect model answer as an acceptable scoring decision if it was extracted and marked wrong correctly. Record any actual scoring defect as rejected with a reason. Resolve defects through an explicit policy or data correction and rebuild evidence in a new output directory before requesting new decisions. Review is a quality check on a sample, so describe that scope honestly.

    python submission/eacl_core.py seal /path/to/new-eacl-evidence /path/to/completed-scoring-review.csv

The seal verifies unchanged evidence, exact frozen review rows, named approvals and independent arithmetic checks. Keep the completed review copy and receipt together. The automated run starts in pending human review. The seal does not constitute submission approval.

## Verified on the full export

The build checked 42,000 source records, retained 41,888 and found 425 with changed scores or reference fields. The parser agreed with the adjudicated extraction on all eight reviewed parser cases when scored against the original question. The independent check reproduced 112 condition cells, 504 paired point estimates and class counts, 10,472 mask memberships, all published Holm adjustments, and eight selected bootstrap calculations. The 50-test suite passed. Build and independent verification took about 86 seconds on the local CPU in total. The scoring review template contains 343 rows awaiting human decisions.

The repaired data motivate a narrower claim about confidence coverage. For Llama-3.2-1B on ARC, the ECE change is +0.192 on the 197 questions with confidence in both modes. It is -0.008 on the 136 questions with both answers also parsed. Report both and describe the selection. Leaving out the two label corrections changes the primary ECE difference by at most 0.004 across the 28 comparisons. These observations remain subject to scoring review.

## Writing and review schedule

| Date in IST | Work |
|---|---|
| December 1–4 | Review repaired scoring and source exclusions. Confirm the final author list, venue eligibility and OpenReview accounts. |
| December 5–8 | Resolve review failures, rebuild if needed, freeze results and check claim-to-table traceability. |
| December 9 | One team writing day. Assign methods and provenance, results and figures, related work and citations, limitations and anonymous artifact, and integration to the five team members. |
| December 10–11 | Independent read-through. Reproduce the main figure and numbers, inspect the PDF, verify references, check style, anonymity, page count and author metadata. |
| December 12 | Submit the approved archival paper through the direct SRW portal. Keep the confirmation and PDF. |

In the main text, motivate confidence elicitation, explain all three denominators and uncertainty, report model and task heterogeneity, and state the practical implications of missing confidence. Put detailed bug diagnostics and repair history in the supplement. The authors should verify all quantitative claims, write or substantively review the paper, and follow the venue's current disclosure rules. Use the anonymous artifact for review and check overlap and simultaneous-submission policy before submitting.
