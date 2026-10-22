# IEEE provisional writing draft

The six-page PDF was compiled with IEEEtran conference format and Tectonic 0.15.0. All six rendered pages were visually inspected. There are no unresolved citation/reference warnings or overfull-box warnings in the final compile log; harmless underfull warnings remain. The built-in compiler's initial setup timed out, so local Tectonic was used.

This is not a final paper: v20 parsing/reference and paraphrase reviews remain unresolved, the v21 repair was stopped in the supplied export, and authors/affiliations are still placeholders. The prose intentionally exposes those limitations. Replace the provisional abstract/conclusion and all dependent results together after final review.

The accuracy, probe and full calibration table rows are generated in the sibling v20-writing folder. The calibration image is generated from independently recomputed matched effects. The copies in tables/ and images/ must remain byte-identical to those generated files.

After rebuilding the writing evidence, refresh the inputs using Python from the repository root:

    python -c "from pathlib import Path; import shutil; p=Path('submission'); [shutil.copyfile(f,p/'ieee-draft/tables'/f.name) for f in (p/'v20-writing').glob('*_rows.tex')]; shutil.copyfile(p/'v20-writing/calibration.png',p/'ieee-draft/images/calibration.png')"

Then compile from this project directory:

    tectonic main.tex --keep-logs

Alternatively use an IEEE-capable LaTeX installation and run pdflatex twice. The source uses primitive table-row input so alignment lookahead does not cross the LaTeX file-input wrapper.

Check the complete PDF after changes; the official long-paper limit is ten pages including figures, tables, references and appendices. Six pages is the current provisional length, not a promise about the final author block or final evidence.
