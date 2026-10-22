# Next server steps after the provisional writing export

The ZIP's saved status says the isolated v21 repair stopped during paraphrase preparation. Its context identifies gsm8k_main_566 as lacking five screened rewrites. The archive includes v20 frozen source and a v21 repair description, but not the current isolated v21 implementation or detailed run log. No tested v21 patch can therefore be supplied from this archive alone.

## 1. Inspect live state without changing the run

Run these commands on your server:

    cd ~/Desktop/bharath/llm-internal-signals-master
    pgrep -af 'run_pipeline.py|review-repair-v21|run_paper_ready|run_everything'
    nvidia-smi
    cat audit/review-repair-v21/status.json
    tail -n 120 audit/review-repair-v21/run.log

Provide the last log lines for diagnosis. If a repair process is active, do not start a second controller. A lock error from a second launcher is distinct from failure of the original process.

## 2. Investigate the actual preparation failure

Inspect the isolated workspace's saved generation and verification evidence for the failing question. Distinguish malformed/truncated output, deterministic rejection, semantic rejection, and failure to obtain five distinct acceptable variants. The age relationship must preserve “three times as old,” rather than the ambiguous “three times older.”

Do not reduce the variant count, automatically approve reviews, reuse old semantic approvals, or silently exclude the question. Do not bypass frozen source/config checks. A changed preparation policy needs recorded source and lineage.

The old canonical launcher still targets v20 according to the repair report. Do not restart it expecting it to finish v21. Use the isolated controller after inspecting its failure and restart semantics. That executable was not included, so this document does not invent a restart command.

## 3. Finish corrected work and fresh review

The documented plan reuses responses only for identical prompts, model revisions and generation settings; reparses them; regenerates changed source prompts and paraphrases; regenerates trace arms; refreshes probe features/labels; and recomputes dependent analysis. Verify receipts and actual counts, not only process exit status.

Complete genuine fresh human paraphrase and scoring reviews. Across both v20 reviews there are 48 distinct known bad rewrites. Repairing known failures does not certify unreviewed variants.

## 4. Export one completed snapshot

Provide the final result directory, exact frozen source/configuration, signed reviews, validation, repair evidence, task receipts, hashes, and repaired-item sensitivity. Preserve v20. Distinguish computation-complete, review-complete, and paper-ready.

The writing bundle's response CSV supports the arithmetic checks, but omitted token/activation checkpoints limit re-extraction and exact parser-position verification. Preserve them on the server.

## 5. Finalize

Replace all provisional tables, figures and narrative values from one reviewed snapshot. Publish the matching source revision, insert author metadata, and inspect the IEEE PDF. Its ten-page limit includes references and appendices. Submission remains pending until the evidence and document are ready.
