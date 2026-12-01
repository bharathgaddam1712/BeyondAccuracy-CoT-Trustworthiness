import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from eacl_core import compare, confirm_review, ece
from verify_eacl_core import metric


def test_frozen_parser_repairs_and_invalid_fields():
    code = """
import sys
import tempfile
from pathlib import Path
from eacl_core import load_frozen_source, parse_answer

with tempfile.TemporaryDirectory() as root:
    load_frozen_source(Path(root))
    sys.path.insert(0, root)
    from src import inference, scoring_policy
    mc = dict(dataset='arc', question='Choose.', choices=['First option.', 'Second option.'])
    percent = dict(dataset='gsm8k', question='What percentage enrolled?', choices=None)
    dollar = dict(dataset='gsm8k', question='How many dollars were spent?', choices=None)
    count = dict(dataset='gsm8k', question='How many apples?', choices=None)
    cases = [
        ('Therefore, the correct answer is:\\\\n\\\\n**(B) Second option.**', mc, 'B'),
        ('Final answer: Answer: (B)\\\\nExplanation follows.', mc, 'B'),
        ('the final answer is Answer: 720.', count, '720'),
        ('Final answer:\\\\n(B) Second option.', mc, 'B'),
        ('Answer: -$10', dollar, '-10'),
        ('Answer: 75%.', percent, '75'),
        ('Answer: -$10', count, None),
        ('Answer: 75%', count, None),
        ('Answer: 5\\\\nAnswer:\\\\nConfidence: 100', count, None),
        ('Answer: 5\\\\nAnswer:\\\\nIt may be 8.', count, None),
        ('Answer: 5\\\\nAnswer:\\\\n\\\\nReasoning first.\\\\n8', count, None),
        ('Answer: (B) First option.', mc, None),
        ('Answer: C', mc, None),
    ]
    for text, item, expected in cases:
        text = text.replace(chr(92)+'n', chr(10))
        assert parse_answer(inference, scoring_policy, text, item, 'cot') == expected, text
    assert inference.parse_confidence("Confidence: 75\\\\nConfidence:".replace(chr(92)+'n', chr(10))) is None
    assert inference.parse_confidence('Confidence: 100%') == 1
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=Path(__file__).parent, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_paired_calibration_matches_independent_metrics():
    a = [dict(confidence=p, correct=y) for p, y in [(0, 0), (1, 0), (.4, 1), (.4, 0)]]
    b = [dict(confidence=p, correct=y) for p, y in [(.1, 0), (.9, 1), (.5, 1), (.5, 0)]]
    for name in ("ece", "brier", "auroc"):
        left = metric([dict(p=r["confidence"], y=r["correct"]) for r in a], name)
        right = metric([dict(p=r["confidence"], y=r["correct"]) for r in b], name)
        result = compare(a, b, name, draws=50)
        assert result["delta"] == pytest.approx(right-left)
        assert result["n"] == 4
        assert result["n_boot_valid"] > 0
    assert ece(np.array([0., 1., 1.]), np.array([0., 1., 0.])) == pytest.approx(1/3)
    assert roc_auc_score([1, 0], [.5, .5]) == .5
    assert compare(a[:2], b[:2], "auroc")["delta"] is None


def test_review_cannot_remove_modify_duplicate_or_auto_approve_rows():
    evidence = dict(key="x", raw_response="Answer: A")
    template = [dict(evidence, decision="", reviewer="", notes="")]
    confirmed = dict(evidence, decision="yes", reviewer="reviewer 1", notes="")
    confirm_review(template, [confirmed])
    for rows in ([], [confirmed, confirmed], template, [dict(confirmed, decision="no")],
                 [dict(confirmed, reviewer="")], [dict(confirmed, raw_response="Answer: B")]):
        with pytest.raises(ValueError):
            confirm_review(template, rows)
