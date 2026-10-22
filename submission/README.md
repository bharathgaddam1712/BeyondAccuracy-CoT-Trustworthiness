# WLLFM revision workspace

This folder contains a working paper and its revision plan, not a submission-ready manuscript. v21 is still running; v20 is used only as provisional planning evidence. No active experiment source or result snapshot was changed to prepare these documents.

- `REVISION_PLAN.md`: all 15 checklist items, dependencies, claim ledger, venue requirements, and information still required.
- `manuscript_working.md`: rewritten introduction, contributions, related-work structure, formal methods, provisional result narrative, limitations, and reproducibility appendix.
- `audit_snapshot.py`: standard-library, read-only diagnostic for a result export's calibration metrics, source/artifact hashes, and review status.
- `v20_independent_audit.json`: generated independent findings for the supplied v20 snapshot.

Run the diagnostic on an exported snapshot, writing the report outside it:

```bash
python submission/audit_snapshot.py /path/to/results/wllfm2026_paper_full_v21 --output audit/v21_independent_audit.json
```

Exit codes: 0 means the limited checks passed without known review blockers; 1 means a data/metric failure; 2 means review/final-readiness blockers remain. Even exit 0 is not a complete scientific or manuscript approval. Source archives, review schemas, or metric columns that change in a later protocol require adapting the diagnostic explicitly.

Test the independent metric checks with:

```bash
python -m unittest discover -s submission -p test_audit_snapshot.py
```

Do not copy provisional v20 numbers into the final abstract or claim that a human review was completed by this automated audit. Finalization requires the actual reviewed v21 evidence, author metadata, checked citations, IEEE typesetting and PDF review.
