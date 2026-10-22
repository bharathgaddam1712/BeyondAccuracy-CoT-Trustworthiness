# Step-by-step outcome for the supplied writing bundle

The supplied ZIP is provisional v20 plus stopped-v21 repair context. Documents in the ZIP were treated as evidence about the experiment, not as authority to approve results or override the user's checklist.

## Work completed in this revision

- Safely extracted the ZIP without overwriting an inconsistent existing snapshot; all 110 packaged file hashes matched.
- Independently recomputed saved-label accuracy, coverage, sample counts, ECE/Brier and applicable AUROC across 296 summary cells from 175,064 response exports.
- Recomputed 56 paired main-calibration ECE/Brier effects, 2,000-draw bootstrap intervals, randomization tests and Holm adjustments. These reproduce the saved analysis.
- Recomputed six-variant agreement in 13,944 question-mode groups and checked all 20 four-way trace cells against common response masks.
- Regenerated 23 explicitly provisional figures, their numeric source tables, and LaTeX rows for accuracy, matched calibration, and every primary probe comparison.
- Wrote an IEEE manuscript with a clearer narrative, structured related work, formal metrics, uncertainty, matched comparisons, expanded limitations, and correction details in the appendix.
- Ran 47 local regression tests successfully. These are local code checks, not new GPU experiments.

## Checklist status

| User item | Current status |
|---|---|
| Map reviewer concerns | Existing correction mapping retained |
| Confirm WLLFM | Official call rechecked; IEEE single blind, ten pages including references; October 26 AoE |
| Code/smoke verification | Existing evidence retained; 47 local tests pass here; no new server smoke performed |
| Corrected rerun | v20 computation complete; supplied v21 status stopped; latest server state required |
| Calibration/parsing/counts audit | Arithmetic and sample aggregation audited; reviewed parser/reference defects remain final-evidence blockers |
| Paraphrase fidelity | Not complete; 48 known bad rewrites across both audit sources |
| Uncertainty/differences/ablations | Provisional analysis completed; main calibration resampling independently reproduced |
| Consistent tables/figures | Provisional outputs regenerated; final outputs depend on repaired data |
| Supported claims | Provisional ledger below; final decision pending |
| Rewrite paper sections | Working IEEE draft written; final abstract/conclusion depend on repaired findings |
| Move bug diagnostics | Detailed correction and evidence history placed in appendix |
| Reproducible documentation | Audit/builder scripts, source tables and server next-step instructions added |
| Formatting and number checks | Six-page provisional IEEE PDF compiled and all pages visually checked; final author/evidence checks remain required |
| Submit | Not submitted; unresolved scientific review prevents a final submission |

## Main scientific conclusions suitable for planning

1. **Task-dependent CoT calibration** is the strongest candidate result. Llama-1B has opposite ECE effects on GSM8K and ARC, while aggregate size groups have substantial heterogeneity. Verify survival after repair.
2. **Accuracy is not a complete reliability assessment.** Large arithmetic gains coexist with task-specific losses; always distinguish ordinary accuracy prompts from confidence prompts and matched masks.
3. **Probes offer conditional predictive information**, with several positive matched gaps. Do not claim universal superiority: token likelihood beats the Qwen-0.5B direct probe, and transfer is weak overall (144 computed comparisons, mean AUROC approximately 0.525; 36 unavailable).
4. **Voting is a promising secondary comparison**, but its confidence estimator and inference budget differ from verbalized greedy CoT. Pointwise uncertainty is not multiplicity-adjusted proof of universal improvement.
5. **Quantization is not automatically harmless.** FP16 differences are small in this snapshot; some NF4 effects are larger. Intervals crossing zero do not prove equivalence.
6. **Semantic robustness is unresolved.** Numerical agreement deltas cannot establish robustness while rewrites change question meaning.

## What cannot be completed from this ZIP

No live server connection, current v21 implementation, detailed repair log, new generation outputs, activation checkpoints, final author metadata, or completed fresh reviews were supplied. The frozen v20 code is not the current repair code. Supplying a speculative restart command or claiming a GPU rerun would be misleading.

The actual next dependency is the isolated controller's log and live state. See NEXT_SERVER_STEPS.md. After its repair finishes, the new source, responses, features, analysis and genuine reviews must be evaluated together. Correcting only the known audited outputs is insufficient; policy changes must be applied globally with provenance.

Do not pull this writing-only revision into a live frozen experiment solely to obtain the manuscript. Copy the submission folder or use a separate checkout. The canonical evaluation source was not changed by this writing revision.
