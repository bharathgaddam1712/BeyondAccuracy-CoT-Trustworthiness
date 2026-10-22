# Beyond Accuracy: Task-Dependent Reliability of Chain-of-Thought in Small Language Models

**Working draft, 2026-10-22 — not for submission.** Methods below describe the available v20 snapshot and must be reconciled with the final v21 source. Numerical examples are explicitly provisional. Author names and affiliations are required for the single-blind submission.

## Abstract

Chain-of-thought (CoT) prompting changes both a language model's answers and the confidence it expresses in them. Evaluating only answer accuracy therefore leaves several deployment questions unresolved: whether reported confidence tracks correctness, whether confidence separates correct from incorrect answers, and whether answers remain stable under meaning-preserving changes to a question. We study these dimensions in seven instruction-tuned models spanning 0.5B to 8B parameters using arithmetic reasoning, selected reasoning subtasks, factual multiple-choice questions, and science questions. The evaluation separates ordinary accuracy prompts from confidence-elicitation prompts, compares conditions on matched questions, and reports parsing coverage alongside calibration and discrimination. Secondary analyses examine supplied reasoning traces, sampled voting, precision changes, and supervised correctness probes. **[Insert two or three final quantitative findings after v21 validation; do not substitute v20 values automatically.]** The study is intended to establish which reliability conclusions survive changes in task, model, confidence coverage, and evaluation protocol. **[Rewrite the concluding sentence to reflect the final supported findings.]**

## 1. Introduction

Small instruction-tuned language models are attractive when memory, latency, or deployment constraints limit model size. A useful evaluation must nevertheless distinguish answering correctly from reporting uncertainty usefully. A model can improve its accuracy while remaining overconfident on its errors. It can also produce stable answers that are consistently wrong, or achieve good aggregate calibration while confidence provides little information about which individual answers will fail.

CoT prompting makes these distinctions especially relevant. By asking a model to produce intermediate reasoning before its answer, CoT changes the inference procedure and the generated context. Previous work establishes its value on reasoning tasks, but an improvement in reasoning accuracy does not itself determine the behavior of confidence or answer stability. The practical question is which reliability properties change together, and under which task and model conditions.

We address three research questions. **RQ1:** How does CoT change operational accuracy, confidence coverage, and calibration within each model and task? **RQ2:** Are changes in calibration accompanied by changes in correctness discrimination and agreement across semantically equivalent questions? **RQ3:** What additional descriptive evidence comes from sampled voting, controlled supplied traces, precision comparisons, and supervised internal probes?

Our contributions are an evaluation that separates these quantities, paired analyses that preserve question identity and expose missingness, and an auditable set of supporting comparisons. The empirical contribution must be stated using the final repaired results. We treat corrections to an evaluation implementation as necessary scientific practice; the main contribution is the evidence produced by the corrected study. We do not infer a universal size threshold or a causal reasoning mechanism from a small collection of model families.

## 2. Related work

### Reasoning prompts and inference-time aggregation

CoT prompting elicits intermediate reasoning steps, and zero-shot reasoning instructions extend this approach beyond demonstrations [Wei et al., 2022; Kojima et al., 2022]. Self-consistency aggregates sampled reasoning trajectories rather than selecting a single greedy completion [Wang et al., 2023]. These approaches motivate evaluating inference procedures, but accuracy and aggregation gains do not by themselves establish calibration or semantic robustness. The present study compares those properties explicitly on the same task subsets.

### Calibration and expressed uncertainty

Calibration asks whether predicted probabilities agree with empirical correctness frequencies. Expected calibration error (ECE) summarizes discrepancies within confidence bins, whereas the Brier score measures squared probabilistic prediction error [Guo et al., 2017]. Work on language-model self-evaluation and elicited confidence shows that uncertainty depends on elicitation format and model training [Kadavath et al., 2022; Tian et al., 2023]. Our focus is a matched direct-versus-CoT comparison in small instruction-tuned models, with separate reporting of confidence coverage and correctness discrimination. ECE, Brier, and AUROC answer different questions and are interpreted separately.

### Prompt sensitivity and answer consistency

Consistency studies examine whether equivalent expressions elicit compatible responses, while prompt-sensitivity studies investigate variation caused by formatting and other prompt features [Elazar et al., 2021; Sclar et al., 2024]. A valid semantic consistency experiment requires that a rewrite preserve the original question's requested quantity, constraints, entities, and answer category. Our agreement measure is defined at the question level, and its interpretation depends on a documented fidelity audit. It does not identify a common internal reasoning path.

### Predictive information in internal representations

Correctness can be studied using a model's expressed probabilities and through supervised predictors of its behavior. These have different supervision and compute budgets. We compare a fixed internal probe with verbalized confidence and token likelihood on identical eligible questions. We interpret an AUROC advantage as predictive evidence under the specified training procedure. It does not establish introspective knowledge or a causal explanation for an answer. **[Complete a focused review of correctness-probing studies and verify citations before submission.]**

Together, these directions motivate an evaluation that distinguishes accuracy, probability calibration, confidence ranking, semantic agreement, and the information available to a trained predictor. The study's gap is the relationship among these measured properties under a shared small-model evaluation protocol, rather than a claim that any individual metric is new.

## 3. Experimental design

### Models and tasks

The v20 design evaluates Qwen2.5-0.5B, Qwen2.5-1.5B, Qwen2.5-3B, Llama-3.2-1B, Llama-3.2-3B, Gemma-2-2B, and Llama-3.1-8B instruction-tuned models. All main conditions use BF16 inference. A matched Llama-3.1-8B comparison separately evaluates FP16 and four-bit NF4; this is an empirical sensitivity analysis rather than an assumption that quantization preserves reliability.

The frozen benchmark mixture comprises 500 GSM8K questions, 500 TruthfulQA MC1 questions, 200 ARC-Challenge questions, and 300 BIG-Bench Hard (BBH) questions: 100 each from logical deduction with three objects, causal judgement, and date understanding. Model and dataset revisions, item identities, and multiple-choice ordering are recorded. Results are primarily task-specific; a micro-average over this mixture gives arithmetic and factual questions greater weight than ARC. Repaired benchmark references or prompts must be disclosed explicitly and accompanied by a repaired-item sensitivity analysis.

### Prompting and scoring

Ordinary accuracy and confidence elicitation are separate experimental axes. Within each axis, direct and CoT conditions request the same final answer format. The confidence axis additionally asks for the probability that the final answer is correct as a percentage from 0 to 100. This directly measures the model's expressed uncertainty and supports matched comparisons with prior confidence-elicitation work. It is one elicitation protocol, not a claim that alternative formulations or token probabilities are equivalent. BBH is included because a short answer can still be followed by a separate confidence field.

Greedy generation uses a common maximum of 2,048 new tokens. Full responses, original token IDs, end-of-sequence termination, and token-cap indicators are retained. A shared token ceiling is a resource constraint, not proof that every response completes. System instructions are folded into the user message where required by a model's chat template.

Dataset-aware parsing extracts supported final-answer declarations and normalizes numeric values or displayed choices under a declared, reference-independent policy. Missing or ambiguous answers count as incorrect for operational accuracy. Confidence is parsed only from supported labelled fields; absent or invalid confidence remains missing. Report answer and confidence coverage for every condition. The final parser must be checked against reviewed edge cases and applied globally rather than patched only on inspected examples.

### Accuracy, calibration, and discrimination

Let y_i be binary correctness and p_i in [0,1] a parsed confidence. Operational accuracy is the mean of y_i over every scheduled response, including parsing failures as incorrect. For a valid-confidence sample S and bins B_b partitioning [0,1], define

\[
\mathrm{ECE}(S)=\sum_b\frac{|B_b|}{|S|}\left|\frac{1}{|B_b|}\sum_{i\in B_b}p_i-\frac{1}{|B_b|}\sum_{i\in B_b}y_i\right|,
\qquad
\mathrm{BS}(S)=\frac{1}{|S|}\sum_{i\in S}(p_i-y_i)^2.
\]

Empty bins contribute zero. The primary ECE uses ten equal-width bins, with the last bin including confidence exactly one. Sensitivity analyses vary bin count and use quantile bins. Every row reports accuracy and mean confidence on exactly the sample used for ECE and Brier. Checks enforce ECE >= |mean(p)-mean(y)| and BS <= (1-mean(y))+(1-mean(p)). These invariants can identify inconsistent aggregation, but cannot establish that the correctness labels themselves are valid.

For paired calibration comparisons, S is the intersection of questions with parsed confidence in both modes. Condition-specific metrics are reported separately and must not be mistaken for matched estimates. Correctness AUROC measures ranking rather than calibration; one-class samples are undefined. Area under the risk-coverage curve summarizes selective prediction and handles tied confidence through expected within-tie ordering.

### Semantic agreement

For an eligible question q, evaluate K=6 versions: the original and five distinct paraphrases with unchanged choices and choice order. Let a_qi be a normalized answer and z_qi indicate successful parsing. Define

\[
A_m(q)=\frac{1}{\binom K2}\sum_{i<j}z_{qi}z_{qj}\mathbf{1}[a_{qi}=a_{qj}],\qquad
\Delta_A=\frac{1}{|Q|}\sum_{q\in Q}\{A_{\mathrm{CoT}}(q)-A_{\mathrm{Direct}}(q)\}.
\]

Missing answers do not agree with one another. Positive delta means greater answer agreement under CoT; negative delta means less agreement. Neither direction establishes correctness or identical reasoning. The v20 preparation subset contains 496 GSM8K and 500 TruthfulQA questions after four disclosed preparation exclusions. **[Replace with the final retained sample and fidelity protocol.]** Automated equivalence checks require independent human assessment because matching numbers and fluent text do not guarantee matching meaning.

### Statistical analysis

Paired percentile bootstrap resamples questions and recomputes each metric, preserving the dependence among a question's paraphrase pairs. Within-question randomization swaps condition labels. The configured budget is 2,000 bootstrap and 2,000 permutation draws. Holm adjustment applies within documented comparison families across model-task cells. Report sample counts, valid bootstrap counts, effect sizes, pointwise intervals, and adjusted p-values. Pointwise intervals are not simultaneous confidence intervals after multiplicity correction. Across-model standard deviations and ranges describe heterogeneity among the fixed evaluated models; question-sampling intervals do not quantify generalization to unseen model families.

### Secondary analyses

The trace experiment compares empty, structured, filler, and shuffled supplied text using the same continuation template and the original question. Eligibility and four-way matched confidence masks are explicit. Standalone trace token counts are matched, while full-prompt token counts are recorded because tokenization at boundaries can differ. Conclusions concern supplied-trace continuations. The CRU ratio is descriptive only when structured text improves ECE over empty text by at least 0.01; positive ratios with a nonpositive gain are not evidence that reasoning is necessary.

Sampled voting uses five CoT completions with temperature 0.7 and top-p 0.95. Winning vote share includes failed parses in the denominator and is compared with greedy verbalized confidence on matched questions. These procedures use different compute budgets and produce different confidence estimators.

Correctness probes use five-fold stratified out-of-fold evaluation. Scaling is fit within each training fold before balanced logistic regression with C=0.5. The designated primary representation is immediately before answer content at approximately 70% of model depth; other positions/layers are exploratory. Extraction uses unpadded saved token sequences. Report matched class counts, probe/confidence/token-likelihood AUROCs, and paired gaps. Confidence intervals conditional on saved out-of-fold predictions exclude full retraining variability. Missing features and insufficient class counts remain explicit.

## 4. Results — provisional narrative, awaiting v21

### Accuracy changes differ across tasks

v20 shows large CoT gains on GSM8K for several models, alongside mixed effects elsewhere. For example, Qwen2.5-0.5B GSM8K accuracy rises from 5.6% to 33.2%, while BBH falls from 35.7% to 27.3%. These are all-response accuracy-axis values, not confidence-mask accuracies. **[Replace with final values, paired intervals, coverage, and corrected-reference sensitivity.]** Present task-specific estimates before any overall average.

### Calibration does not follow a universal size rule

The provisional matched results show within-model sign reversals. Llama-3.2-1B ECE changes by -0.156 on GSM8K, with interval [-0.221,-0.098] and n=255, but by +0.202 on ARC, with interval [0.115,0.281] and n=197. Both v20 adjusted p-values are approximately 0.014. Lower ECE is better, so these indicate opposite directions under the same prompting comparison. The GSM8K estimate conditions on only 255 of 500 questions. **[Recompute and replace from v21; add Brier and discrimination results rather than inferring them from ECE.]**

### Consistency awaits validated semantic fidelity

No v20 consistency claim is eligible for the final paper. The human sample rejects 47/200 rewrites, including 39/100 TruthfulQA rewrites. Meaning changes can produce disagreement even when the model is answering faithfully. **[Insert final question-level comparisons only after repair and fresh review; otherwise revise the paper scope and omit this empirical claim.]**

### Internal signals provide conditional predictive evidence

The provisional primary Gemma direct probe has a matched AUROC gap over verbalized confidence of 0.316, interval [0.273,0.355], n=793. This is stronger evidence than comparing unrelated AUROC ranges. It does not establish universal superiority: for Qwen2.5-0.5B direct, token likelihood AUROC is 0.678 while the primary probe AUROC is 0.649 on the same 800 questions. **[Replace all values after refreshed probe training; report every primary comparison and class count.]**

### Supporting comparisons

**[Insert a compact, balanced account of final quantization, trace, and sampled-voting results. Include null or unfavorable results. Keep full model-task tables in the artifact repository or permitted supplementary material. Do not claim that an interval crossing zero establishes equivalence.]**

## 5. Discussion and limitations

Reliability is multidimensional. A lower average confidence error does not ensure that confidence identifies individual failures, and answer agreement can reflect stable misconceptions. Deployment decisions therefore require the metric that matches the intended action, such as confidence-based deferral, rather than accuracy alone. The present experiments characterize these distinctions for the evaluated models and prompts; they do not validate a general deployment policy.

The model sample is small, uneven across families and sizes, and limited to instruction-tuned checkpoints. This prevents a clean causal attribution to parameter count. The benchmarks emphasize constrained answers and do not represent open-ended dialogue or domain-specific risk. Aggregating the unequal task mixture can obscure important differences, so task-level estimates remain primary.

Output compliance introduces selection. Calibration on parsed confidences and probe comparisons on available features are conditional quantities; matched intersections reduce denominator mismatches but do not eliminate missingness bias. Operational accuracy includes formatting failures and should be interpreted alongside answer coverage. Greedy decoding removes sampling variability for a fixed execution, not uncertainty from a finite question sample or variation across hardware and kernels.

Semantic fidelity is a measurement assumption. Automated rewriting and verification can preserve surface features while changing the requested quantity, category, or premise. Human auditing must therefore accompany any semantic robustness claim. The same limitation applies to benchmark errata: repaired prompts create a documented benchmark variant and require sensitivity checks, not a silent claim of unchanged source data.

The supervised probes receive correctness labels unavailable to zero-shot verbalized confidence. Their advantage is evidence about a trained predictor, not proof that a model internally knows it is wrong. Conditional out-of-fold bootstrap intervals omit training uncertainty. Later token positions can include information unavailable at decision time and remain exploratory. Supplied-trace interventions also do not isolate the causal role of the original hidden reasoning process.

## 6. Conclusion

**[Write after final evidence approval.]** State the strongest supported task-dependent finding, one practical evaluation implication, and the scope boundary. Do not assert a universal size threshold, a formatting-only confidence mechanism, or accepted-paper status.

## Appendix: evaluation corrections and reproducibility

The original calibration conclusions were re-evaluated after correcting measurement and reporting defects. The final artifact should document endpoint-inclusive binning, shared metric masks, full-response storage, parser policy, provenance, and agreement between table and figure inputs. Historical values remain separate from the revised result set. The appendix describes diagnostics; the main scientific claims use the corrected final data.

Release the exact source/configuration matching the final manifest, frozen item identifiers and choice orders, prompt templates, scoring policy, versioned errata, response schema, audit decisions, generation settings, probe folds/positions, analysis commands, and table/figure provenance. Include accessible instructions for obtaining gated models without distributing their weights or credentials. The public code revision must match the evaluated implementation; the currently published initial revision alone does not establish that match.

## Reference verification notes

Verified primary pages for the initial draft: Wei et al., https://arxiv.org/abs/2201.11903; Guo et al., https://proceedings.mlr.press/v70/guo17a.html; Kadavath et al., https://arxiv.org/abs/2207.05221; Tian et al., https://arxiv.org/abs/2305.14975. Other author-year references above are candidates from the historical bibliography and require source verification before submission. Add benchmark, model, probing, proper-scoring, NF4, and statistical references as appropriate; verify metadata rather than treating the old bibliography as authoritative.
