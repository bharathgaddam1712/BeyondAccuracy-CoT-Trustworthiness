# WLLFM revision tracker

Updated 2026-10-22. The newly supplied ZIP reports v21 stopped during paraphrase preparation; this supersedes the earlier report that it was running. Live server status has not been observed. v20 remains provisional. Do not alter a live server run or combine v20 and v21 tables.

## Working paper

**Beyond Accuracy: Task-Dependent Reliability of Chain-of-Thought in Small Language Models**

Primary question: when CoT changes accuracy, do calibration, correctness discrimination, and answer consistency change in the same direction? Use model-by-task comparisons rather than an assumed universal 3B boundary. Include consistency only if final semantic fidelity is defensible. Probes are secondary predictive evidence. Code corrections belong in reproducibility documentation and a compact appendix, not the headline contributions.

## Checklist and dependencies

| # | Work item | Status | Completion requirement |
|---|---|---|---|
| 1 | Corrected experiments | v20 complete; exported v21 status stopped | Investigate the isolated repair log, finish v21, export frozen source and receipts, reconcile tasks |
| 2 | Metrics, parsing, counts | v20 arithmetic independently checked; final audit pending | Recompute final raw metrics; adjudicate parser/reference defects globally; disclose paired masks |
| 3 | Paraphrase fidelity | Blocked on v21 and human review | Resolve observed failure classes; review final variants; preserve signed decisions and exclusions |
| 4 | Uncertainty and ablations | v20 available, provisional | Recompute final question-level intervals/tests, Holm families, model SD/ranges, coverage and repaired-item sensitivity |
| 5 | Tables and figures | 23 provisional plots and LaTeX rows regenerated; final outputs pending | Generate final outputs from one repaired snapshot and compare common masks |
| 6 | Claims | Provisional scope selected | Approve a claim ledger against final matched effects and uncertainty, including negative findings |
| 7 | Abstract, introduction, contributions | Working draft written | Replace editorial placeholders and make abstract agree with final evidence |
| 8 | Related work | Reorganized working draft | Verify bibliography and add focused recent relevant work before submission |
| 9 | Methods and metrics | Formal working draft written | Compare every statement with final frozen source, prompts, parser and config |
| 10 | Results | Provisional narrative written | Insert final denominators, effects, pointwise intervals, multiplicity-adjusted tests and coverage |
| 11 | Bug diagnostics | Appendix outline written | Add concise correction history and final invariant checks, without historical numbers in main results |
| 12 | Limitations | Expanded working draft written | Update fidelity, source errata, coverage, probe and compute limitations after final audit |
| 13 | Reproducibility | Public code exists; final revision pending | Publish exact source corresponding to final manifest, prompts/configs, item IDs and artifact instructions |
| 14 | Format and proofread | Six-page provisional IEEE PDF compiled and visually checked; final review pending | Single blind; actual author metadata; all content <=10 pages; reconcile final numbers |
| 15 | Submit | Pending | User checks author/order/affiliations and final PDF; submit through official workshop portal |

## Sequence while v21 is repaired

1. Review `manuscript_working.md` for scope and narrative. Its provisional results are planning evidence, not a final findings section.
2. Reserve main-text space for accuracy/calibration, coverage, and one compact probe comparison. Keep trace, vote and quantization detail secondary. Do not prune studies because their outcomes are unfavorable.
3. Record genuine paraphrase and scoring judgments. An automated agent cannot sign these off as a human reviewer. Do not change reviewed decisions merely to clear a readiness gate.
4. Collect author names, author order, affiliations, corresponding email, funding, and any prior public versions. No credentials are needed in chat.

## After v21 finishes

Provide the full exported result folder plus its repair report and frozen source archive. It should contain the manifest/config, validation, raw outputs, summary tables, figure CSVs, audit files, activations/probe predictions where practical, and task receipts. Verify that exported files describe the finished run rather than an in-progress directory.

Audit in this order: source/config provenance -> response-key/sample counts -> parsing/reference correctness -> same-mask metrics -> uncertainty/multiplicity -> fidelity -> dependent probes/ablations -> exact table/figure agreement -> human-review readiness. A failed step is resolved before final claims are frozen. Reuse unaffected responses where documented; do not automatically restart all GPU work.

If fidelity remains unresolved, remove consistency from the final empirical claim set and revise the paper scope transparently; do not present contaminated agreement as paraphrase robustness. If primary scoring remains unresolved, postpone final numerical claims.

## Provisional claim ledger

| Candidate statement | v20 evidence | Final condition |
|---|---|---|
| CoT calibration effects vary by task and model | Llama-1B matched ECE improves on GSM8K, worsens on ARC | Reproduce in repaired matched analysis; report masks and intervals |
| Aggregate accuracy gains can hide task-specific losses | Large GSM8K gains, mixed ARC/BBH/TruthfulQA changes | Verify all-response accuracy and parser coverage for each cell |
| A probe can discriminate correctness better than verbal confidence | Several matched AUROC gaps with positive intervals | Refresh affected labels/features; compare token likelihood; disclose supervised training |
| CoT improves or worsens semantic paraphrase robustness | v20 consistency deltas exist | Not supportable until semantic fidelity is repaired and reviewed |
| A universal 3B trustworthiness boundary exists | Not established by this design | Do not claim; models/families/tasks are too sparse to identify a universal threshold |
| Confidence is merely reformatted, or reasoning has no resolution benefit | Not established by these analyses | Do not claim; nonsignificance and decodability are not mechanistic proof |

## Venue requirements checked

Official call: https://appliedmachinelearning-lab.github.io/wllfm2026/ (checked 2026-10-22). Deadline October 26, 2026, AoE. Single-blind IEEE conference format. Long paper maximum ten pages including all tables, figures and references; short paper maximum five pages. Do not assume an unlimited appendix or an accepted external supplement without checking the submission system. A realistic long-paper budget is roughly 1 page introduction/abstract, 1 related work, 2 methods, 3 results, 1 discussion/limitations and 2 references/remaining material; adjust after actual typesetting.

Final acceptance and submission are not completed by producing a draft or passing numerical checks.
